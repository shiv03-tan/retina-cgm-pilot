"""Step 2. Frozen DINOv3 features for iCare Eidon colour photos (GPU).

python extract_features.py --root /data/aireadi --out work --batch 64 --workers 16
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, pydicom, timm, torch
from pydicom.pixels import pixel_array
from torch.utils.data import DataLoader, Dataset
from build_table import pid


def region(x):
    x = str(x).lower()
    if "mosaic" in x: return None
    return next((r for k, r in (("macula", "central"), ("nasal", "nasal"), ("temporal", "temporal")) if k in x), None)


def load_rgb(path, size, flip):
    """DICOM -> square RGB float in [0,1]. Left eyes are mirrored so nasal/temporal line up."""
    ds = pydicom.dcmread(path)
    img = np.asarray(pixel_array(ds))            # pydicom 3 converts YBR to RGB here
    if img.ndim == 4: img = img[0]
    if img.ndim != 3: raise ValueError(f"not a colour image, shape {img.shape}")
    fg = img.max(-1) > 15                        # crop the black surround
    r, c = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    if len(r) and len(c): img = img[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    if flip: img = img[:, ::-1]
    t = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
    h, w = t.shape[1:]; s = max(h, w)
    t = torch.nn.functional.pad(t, ((s - w) // 2, s - w - (s - w) // 2, (s - h) // 2, s - h - (s - h) // 2))
    return torch.nn.functional.interpolate(t[None], (size, size), mode="bilinear", antialias=True)[0].clamp(0, 1)


def quality(t):
    """Acquisition statistics only: brightness, contrast, colour balance, sharpness."""
    g = t.mean(0); m = g > 0.06
    px = t[:, m] if m.any() else t.flatten(1)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return torch.cat([px.mean(1), px.std(1), lap.std()[None], m.float().mean()[None]])


class Photos(Dataset):
    def __init__(s, df, root, size, mean, std):
        s.df, s.root, s.size = df.reset_index(drop=True), Path(root), size
        s.mean, s.std = torch.tensor(mean)[:, None, None], torch.tensor(std)[:, None, None]
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]
        try:
            t = load_rgb(s.root / r.filepath.lstrip("/"), s.size, r.eye == "L")
            return i, (t - s.mean) / s.std, quality(t), ""
        except Exception as e:
            return i, torch.zeros(3, s.size, s.size), torch.zeros(8), f"{type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True); p.add_argument("--out", default="work")
    p.add_argument("--model", default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--size", type=int, default=512); p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--random-weights", action="store_true", help="pipeline test only")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(root / "retinal_photography/manifest.tsv", sep="\t", dtype=str)
    d = man[man.manufacturers_model_name.str.contains("eidon", case=False, na=False)
            & man.imaging.str.contains("color", case=False, na=False)].copy()
    d["region"] = d.anatomic_region.map(region); d = d[d.region.notna()]
    d["person_id"] = d.person_id.map(pid); d["eye"] = d.laterality.str.strip().str.upper().str[0]
    if d.empty: raise SystemExit("No Eidon colour photos matched. Check the manifest values.")
    if not d.eye.isin(["L", "R"]).all(): raise SystemExit(f"Unexpected laterality: {d.laterality.unique()}")
    have = d.groupby("person_id").region.nunique()
    print(d.groupby(["region", "eye"]).person_id.nunique().unstack().to_string())
    print(f"Participants with all three fields: {(have == 3).sum()} of {len(have)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = timm.create_model(a.model, pretrained=not a.random_weights, num_classes=0, img_size=a.size).eval().to(dev)
    cfg = net.pretrained_cfg; skip = net.num_prefix_tokens
    dl = DataLoader(Photos(d, root, a.size, cfg["mean"], cfg["std"]), batch_size=a.batch,
                    num_workers=a.workers, pin_memory=dev == "cuda")
    F = np.zeros((len(d), 2 * net.num_features), np.float32); Q = np.zeros((len(d), 8), np.float32)
    err = [""] * len(d)
    with torch.inference_mode(), torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        for k, (i, x, q, e) in enumerate(dl):
            z = net.forward_features(x.to(dev, non_blocking=True))
            F[i] = torch.cat([z[:, 0], z[:, skip:].mean(1)], 1).float().cpu().numpy()
            Q[i] = q.numpy()
            for j, msg in zip(i.tolist(), e): err[j] = msg
            if k % 50 == 0: print(f"{min((k + 1) * a.batch, len(d))}/{len(d)} images", flush=True)
    d = d.reset_index(drop=True); d["error"] = err; ok = d.error.eq("").to_numpy()
    d[~ok].to_csv(out / "image_errors.csv", index=False)
    print(f"Images that failed to load: {(~ok).sum()} (see image_errors.csv)")
    if not ok.any(): raise SystemExit("Every image failed. Read image_errors.csv first.")
    d = d[ok].reset_index(drop=True)
    np.savez(out / "features.npz", person=d.person_id.to_numpy(str), region=d.region.to_numpy(str),
             eye=d.eye.to_numpy(str), feat=F[ok], quality=Q[ok])
    print(f"Wrote {out/'features.npz'}")


if __name__ == "__main__":
    main()
