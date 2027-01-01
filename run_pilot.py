"""Step 3. Does the retina add to clinical variables, and does the periphery add to the centre?

python run_pilot.py --out work --outcome tir --clinical tabpfn

M1 clinical | M2 +central | M3 +peripheral | M4 +central+peripheral
Controls: SHUF (M4 with images from the wrong people), QUAL (M1 + image-quality statistics).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from build_table import CORE, EXTENDED

ALPHAS = np.logspace(0, 6, 25)


def clinical_model(kind, seed):
    if kind == "tabpfn":
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(random_state=seed)
    if kind == "gbm":
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                             min_samples_leaf=20, random_state=seed)
    return make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(ALPHAS))


def fit_fold(C, blocks, y, tr, te, kind, k, seed):
    """Clinical model, then a ridge head on its out-of-fold residuals. Nothing sees test rows."""
    oof = np.zeros(len(tr))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(tr):
        oof[b] = clinical_model(kind, seed).fit(C[tr[a]], y[tr[a]]).predict(C[tr[b]])
    base = clinical_model(kind, seed).fit(C[tr], y[tr]).predict(C[te])
    out = {"M1": base}
    for name, X in blocks.items():
        kk = min(k, X.shape[1], len(tr) - 1)      # same number of components for M2, M3, M4
        head = make_pipeline(StandardScaler(), PCA(kk, random_state=seed), RidgeCV(ALPHAS))
        out[name] = base + head.fit(X[tr], y[tr] - oof).predict(X[te])
    return out


def r2(y, p, w=None):
    w = np.ones_like(y) if w is None else w
    return 1 - (w * (y - p) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()


def boot(stat, n, B, seed):
    rng = np.random.default_rng(seed)
    v = np.array([stat(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(B)])
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="work"); p.add_argument("--outcome", default="tir", choices=["tir", "cv", "mean_glucose", "tar"])
    p.add_argument("--cohort", default="t2d", choices=["t2d", "all"])
    p.add_argument("--clinical", default="tabpfn", choices=["tabpfn", "gbm", "ridge"])
    p.add_argument("--clinical-set", default="core", choices=["core", "extended"])
    p.add_argument("--min-days", type=float, default=7); p.add_argument("--components", type=int, default=64)
    p.add_argument("--repeats", type=int, default=5); p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); out = Path(a.out)

    t = pd.read_csv(out / "table.csv", dtype={"person_id": str}).set_index("person_id")
    z = np.load(out / "features.npz")
    def pool(key, regions):                       # mean within eye, then across eyes, then across fields
        m = np.isin(z["region"], regions)
        d = pd.DataFrame(z[key][m]); idx = [z["person"][m], z["region"][m], z["eye"][m]]
        return d.groupby(idx).mean().groupby(level=[0, 1]).mean().groupby(level=0).mean()
    cen, per = pool("feat", ["central"]), pool("feat", ["nasal", "temporal"])
    q = pool("quality", ["central", "nasal", "temporal"])
    fields = pd.Series(z["region"]).groupby(z["person"]).nunique()

    steps = [("participants in table", len(t))]
    if a.cohort == "t2d":
        g = t.study_group.astype(str).str.lower()
        t = t[g.str.contains("oral") | g.str.startswith("insulin")]
        if t.empty: raise SystemExit(f"No treated-diabetes group found among {g.unique()}")
        steps.append(("on glucose-lowering treatment", len(t)))
    t = t[t.cgm_days >= a.min_days]; steps.append((f"CGM >= {a.min_days:g} days", len(t)))
    t = t[t.hba1c.notna()]; steps.append(("HbA1c available", len(t)))
    t = t[t.index.isin(fields.index[fields == 3])]; steps.append(("all three Eidon fields", len(t)))
    print("Cohort flow"); [print(f"  {n:5d}  {s}") for s, n in steps]
    if len(t) < 50: raise SystemExit("Too few participants. The mini dataset is for testing code, not results.")

    cols = ["age"] + [c for c in {**CORE, **(EXTENDED if a.clinical_set == "extended" else {})} if t[c].notna().mean() > .5]
    C = pd.concat([t[cols], pd.get_dummies(t.study_group)], axis=1).to_numpy(float)
    y = t[a.outcome].to_numpy(float); n = len(y); site = t.clinical_site.astype(str).to_numpy()
    Xc, Xp, Xq = (d.loc[t.index].to_numpy(float) for d in (cen, per, q))
    both = np.hstack([Xc, Xp])

    sums, count = {}, 0
    for r in range(a.repeats):
        s = a.seed + r; perm = np.random.default_rng(1000 + s).permutation(n)
        blocks = {"M2": Xc, "M3": Xp, "M4": both, "SHUF": both[perm], "QUAL": Xq}
        for tr, te in KFold(5, shuffle=True, random_state=s).split(y):
            for k, v in fit_fold(C, blocks, y, tr, te, a.clinical, a.components, s).items():
                sums.setdefault(k, np.zeros(n))[te] += v
        print(f"repeat {r + 1}/{a.repeats} done", flush=True)
    P = {k: v / a.repeats for k, v in sums.items()}

    print(f"\nOutcome: {a.outcome}   n={n}   sd={y.std():.1f}   clinical model: {a.clinical}")
    print("model    R2      MAE"); [print(f"{k:5s} {r2(y, v):6.3f}  {np.abs(y - v).mean():6.2f}") for k, v in P.items()]
    res = {"n": n, "args": vars(a), "flow": steps, "r2": {k: r2(y, v) for k, v in P.items()}, "delta": {}}
    print("\nGain in R2 (95% CI, participant bootstrap)")
    for name, hi, lo in [("PRIMARY retina beyond clinical   M4-M1", "M4", "M1"),
                         ("PRIMARY periphery beyond centre  M4-M2", "M4", "M2"),
                         ("centre beyond periphery          M4-M3", "M4", "M3"),
                         ("control: shuffled images       SHUF-M1", "SHUF", "M1"),
                         ("control: image quality only    QUAL-M1", "QUAL", "M1"),
                         ("retina beyond image quality    M4-QUAL", "M4", "QUAL")]:
        ci = boot(lambda w: r2(y, P[hi], w) - r2(y, P[lo], w), n, a.boot, a.seed)
        d = r2(y, P[hi]) - r2(y, P[lo]); res["delta"][f"{hi}-{lo}"] = [d, *ci]
        print(f"  {name}  {d:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    # HbA1c-matched pairs: same treatment group, similar HbA1c and age, clearly different outcome
    diff = lambda v: np.abs(v[:, None] - v[None])
    grp = t.study_group.to_numpy(); gap = {"tir": 10, "tar": 10, "cv": 5, "mean_glucose": 20}[a.outcome]
    A = (np.triu(np.ones((n, n), bool), 1) & (diff(t.hba1c.to_numpy()) <= .2) & (diff(t.age.to_numpy(float)) <= 5)
         & (grp[:, None] == grp[None]) & (diff(y) >= gap)).astype(np.float32)
    if A.sum() >= 50:
        right = {k: A * ((y[:, None] > y[None]) == (P[k][:, None] > P[k][None])) for k in ("M1", "M4")}
        f = lambda k, w: (w @ right[k] @ w) / max(w @ A @ w, 1)
        one = np.ones(n, np.float32); d = f("M4", one) - f("M1", one)
        ci = boot(lambda w: f("M4", w.astype(np.float32)) - f("M1", w.astype(np.float32)), n, min(a.boot, 500), a.seed)
        res["matched"] = {"pairs": int(A.sum()), "M1": float(f("M1", one)), "M4": float(f("M4", one)), "delta": [float(d), *ci]}
        print(f"\nHbA1c-matched pairs ({int(A.sum())}): correct ranking M1 {f('M1', one):.3f}, M4 {f('M4', one):.3f}, "
              f"gain {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    wins = 0
    if len(set(site)) > 1:
        print("\nLeave-one-site-out (M4-M1, M4-M2)"); res["site"] = {}
        for tr, te in LeaveOneGroupOut().split(y, groups=site):
            f = fit_fold(C, {"M2": Xc, "M4": both}, y, tr, te, a.clinical, a.components, a.seed)
            d1, d2 = (r2(y[te], f["M4"]) - r2(y[te], f[k]) for k in ("M1", "M2")); wins += d1 > 0
            res["site"][site[te][0]] = [len(te), d1, d2]; print(f"  {site[te][0]:12s} n={len(te):4d}  {d1:+.4f}  {d2:+.4f}")
    D = res["delta"]; go = D["M4-M1"][1] > 0 and D["M4-QUAL"][1] > 0 and wins >= 2
    res["decision"] = {"retina_adds": bool(go), "periphery_adds": bool(go and D["M4-M2"][1] > 0)}
    print("\nDecision: retina adds information:", "YES" if go else "NO",
          "| periphery adds to centre:", "YES" if res["decision"]["periphery_adds"] else "NO")
    f = out / f"results_{a.outcome}_{a.cohort}_{a.clinical}_{a.clinical_set}.json"
    f.write_text(json.dumps(res, indent=2, default=float))
    pd.DataFrame({"y": y, **P}, index=t.index).to_csv(f.with_suffix(".predictions.csv")); print(f"Wrote {f}")


if __name__ == "__main__":
    main()
