# Retina beyond HbA1c: pilot

Tests whether iCare Eidon photographs improve prediction of CGM time in range (70-180 mg/dL)
beyond clinical variables, and whether the nasal and temporal fields add to the central field.

## Run
1. `pip install -r requirements.txt`
2. `bash selftest.sh` checks the GPU, the DINOv3 download and the code on fake data.
3. Download these parts of AI-READI, keeping the folder layout: `participants.tsv`, `clinical_data/`,
   `wearable_blood_glucose/`, `retinal_photography/manifest.tsv` and the Eidon colour photographs.
4. `bash run.sh /path/to/aireadi`

Start with the mini dataset (100 participants) to check file names. Do not report results from it.

## Check before trusting a result
- `build_table.py` prints the source name matched to each clinical variable. Fix any "NOT FOUND".
- Read `cgm_errors.csv` and `image_errors.csv`.
- The shuffled-image control (SHUF-M1) should be close to zero.

## Design
| Model | Input |
|---|---|
| M1 | Clinical variables |
| M2 | M1 + central field |
| M3 | M1 + nasal and temporal fields |
| M4 | M1 + all three fields |

- Cohort: participants on glucose-lowering treatment, at least 7 days of CGM, HbA1c, all three fields.
- The clinical model is fitted first. A ridge head then predicts its out-of-fold residuals from frozen
  DINOv3 features. PCA, scaling and tuning use training folds only.
- M2, M3 and M4 use the same number of principal components.
- "Retina adds information" needs: M4-M1 and M4-QUAL intervals above zero, and a positive M4-M1 gain
  at two or more held-out sites. "Periphery adds" also needs the M4-M2 interval above zero.

## Limits
- Sex and medications are controlled-access variables and are not in the clinical model.
- M4 uses more photographs than M2. A matched image-count control is still needed for a paper.
- The bootstrap resamples participants, not model training.
