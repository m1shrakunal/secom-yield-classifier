# Semiconductor Manufacturing Process: Pass/Fail Yield Classifier

A complete, leak-free machine learning capstone project built on the **UCI SECOM** semiconductor manufacturing sensor dataset. It explores high-dimensional noisy sensor signals under severe class imbalance (`93.36%` Pass vs `6.64%` Fail), answers whether all `590` sensor features are needed, and produces a serialized end-to-end prediction pipeline.

## Live demo and instructions

- **Live app:** [https://secom-yield-checker.onrender.com](https://secom-yield-checker.onrender.com) *(free Render instance may sleep after ~15 minutes idle)*
- **User guide & sample files:** See [INSTRUCTIONS.md](INSTRUCTIONS.md) for how to use the web app, which files in `sample_files/` to upload, expected results, limits, and troubleshooting.

## Problem Statement

Modern semiconductor fabs monitor hundreds of inline sensors per production entity, but many signals are missing, constant, redundant, or noisy. The objectives are to:

1. Build a reproducible, leak-free binary classifier predicting **Pass (`0`)** vs **Fail (`1`)** yield.
2. Properly handle the `14.07 : 1` class imbalance so the model catches defective units instead of relying on misleading accuracy (`93.36%` on the full dataset, `93.31%` on the `314`-row test split, by always predicting Pass).
3. Test whether all `590` sensor features are required by comparing full features against correlation filtering, PCA, and Random Forest top-40 selection.

## Dataset Source

- **Dataset:** [UCI Machine Learning Repository — SECOM Data Set](https://archive.ics.uci.edu/dataset/179/secom) (Michael McCann & Adrian Johnston, donated `2008-11-19`)
- **Files included (read-only):**
  - `secom.data`: `1,567` rows × `590` space-separated numeric sensor signals (`NaN` for missing values)
  - `secom_labels.data`: `1,567` rows with target label (`-1` = Pass, `1` = Fail) and timestamp (`"dd/mm/YYYY HH:MM:SS"`)
  - `secom.names`: Original dataset documentation (notes 1,567 examples, 104 fails, and 40-feature kernel ridge baselines with BER `33.5%–40.1%`)

## Project Structure

```text
Sensor dataset/
├── Capstone2_Semiconductor.ipynb   # Main report notebook (Sections 0–7, all outputs saved)
├── app.py                          # Lightweight Flask web app for single-chip & batch CSV screening
├── test_app.py                     # pytest checks for /api/predict (metrics, bad cols, row limit)
├── render.yaml                     # Render Blueprint config (free Python web service)
├── INSTRUCTIONS.md                 # Plain-English guide for using the live/local app
├── sample_files/                   # Four small CSVs for trying batch uploads
├── templates/
│   └── index.html                  # Single-page UI (no JS framework, no CDN, light/dark + mobile)
├── data/
│   └── test_chips.csv              # 314 held-out test chips (chip_id, true_label, 40 selected sensors)
├── models/
│   └── best_model.pkl              # Final saved imblearn pipeline (SVM, Variant D: RF Top-40)
├── requirements.txt                # Pinned notebook & training dependencies
├── requirements-app.txt            # Minimal pinned dependencies for the Flask app
├── README.md                       # Project documentation and summary of results
├── secom.data                      # Raw sensor signals (read-only)
├── secom_labels.data               # Raw labels and timestamps (read-only)
└── secom.names                     # Dataset description (read-only)
```

## How to Run

Requires Python 3.11 or newer (the notebook was executed on Python 3.13).

1. Install the pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch Jupyter and open `Capstone2_Semiconductor.ipynb`:
   ```bash
   jupyter notebook Capstone2_Semiconductor.ipynb
   ```
3. Click **Kernel → Restart Kernel and Run All Cells** (full execution takes roughly `4–6` minutes on an 8-core CPU).
4. To execute headlessly from the command line:
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 Capstone2_Semiconductor.ipynb
   ```
5. To load the saved final pipeline for inference (`X_new` with the `442` cleaned sensor columns), **use `scikit-learn==1.8.0`** (the version pinned in `requirements.txt`, as other versions may emit warnings or fail to unpickle):
   ```python
   import joblib
   model = joblib.load("models/best_model.pkl")
   preds = model.predict(X_new)            # 0 = Pass, 1 = Fail
   scores = model.decision_function(X_new) # signed margin score
   ```
   The model needs exactly the `442` cleaned sensor columns:
   ```python
   cols = model.named_steps["imputer"].feature_names_in_   # the 442 cleaned sensor columns
   preds = model.predict(raw_df[cols])                      # raw_df: new chips' sensor data with these columns
   ```
   Missing values (`NaN`) are filled by the pipeline's median imputer, and SMOTE is applied only during training, not at prediction time.

## Run the app

A minimal single-page Flask web app wraps `models/best_model.pkl` for interactive chip screening, live threshold tuning, and batch CSV uploads:

```bash
pip install -r requirements-app.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser. This app is a demo of a screening aid, with `11/21` fails caught and `61` false alarms on the `314` held-out test chips. It lets you inspect held-out test chips (random / real fail / real pass), upload `F0..F589` CSVs or headerless 590-column `secom.data`-style files (up to `5,000` rows / `16 MB`), adjust the alert threshold (`-1` to `1`, default `0`), and download predictions as CSV.

*Dev tests (optional):* `pytest` is not in `requirements-app.txt`. To run the API test suite:

```bash
pip install pytest
pytest test_app.py
```

## Summary of Results (Untouched Test Set: 293 Pass, 21 Fail)

All preprocessing (`SimpleImputer`, `StandardScaler`, feature reduction/PCA, and `SMOTE`) was fitted strictly inside an `imblearn.pipeline.Pipeline` during 5-fold `StratifiedKFold` `GridSearchCV` optimizing **`F1 (fail)`**.

| Model | Variant | Features | CV F1 (fail) | Train Acc | Test Acc | Gap (Tr−Te) | Precision (fail) | Recall (fail) | F1 (fail) | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM** *(Selected)* | **D: RF Top-40** | **40** | **0.2022** | **0.7694** | **0.7739** | **-0.0045** | **0.1528** | **0.5238** | **0.2366** | **0.7390** | **0.1522** |
| Logistic Regression | D: RF Top-40 | 40 | 0.1915 | 0.7534 | 0.7548 | -0.0014 | 0.1316 | 0.4762 | 0.2062 | 0.7344 | 0.1571 |
| Random Forest | A: All 442 | 442 | 0.2233 | 0.9705 | 0.9013 | +0.0692 | 0.1875 | 0.1429 | 0.1622 | 0.7146 | 0.1353 |
| SVM | A: All 442 | 442 | 0.1783 | 0.9306 | 0.8662 | +0.0643 | 0.1379 | 0.1905 | 0.1600 | 0.5950 | 0.1079 |
| Logistic Regression | A: All 442 | 442 | 0.2096 | 0.9146 | 0.7898 | +0.1248 | 0.1053 | 0.2857 | 0.1538 | 0.6451 | 0.1283 |
| Random Forest | D: RF Top-40 | 40 | 0.2088 | 0.9952 | 0.9236 | +0.0716 | 0.2857 | 0.0952 | 0.1429 | 0.7231 | 0.1925 |
| Logistic Regression | B: Corr<=0.95 | 265 | 0.2159 | 0.8675 | 0.8089 | +0.0586 | 0.1020 | 0.2381 | 0.1429 | 0.6553 | 0.1497 |
| GaussianNB | A: All 442 | 442 | 0.1165 | 0.2346 | 0.2548 | -0.0201 | 0.0723 | 0.8571 | 0.1333 | 0.5488 | 0.0747 |
| SVM | B: Corr<=0.95 | 265 | 0.2004 | 0.8396 | 0.7739 | +0.0657 | 0.0833 | 0.2381 | 0.1235 | 0.6293 | 0.1059 |
| Logistic Regression | C: PCA 95% | 158 | 0.1865 | 0.7510 | 0.6879 | +0.0631 | 0.0674 | 0.2857 | 0.1091 | 0.5547 | 0.1014 |
| SVM | C: PCA 95% | 158 | 0.1701 | 0.9457 | 0.8535 | +0.0922 | 0.0690 | 0.0952 | 0.0800 | 0.5493 | 0.1014 |
| XGBoost | A: All 442 | 442 | 0.1849 | 0.9753 | 0.9140 | +0.0612 | 0.1250 | 0.0476 | 0.0690 | 0.6566 | 0.1172 |

**Repeated CV Stability Check (`RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`, `X_train` only):**

| Model | Mean CV F1 | Std CV F1 | Min Fold F1 | Max Fold F1 |
| :--- | ---: | ---: | ---: | ---: |
| LogReg (`B: Corr<=0.95`) | 0.2004 | 0.0538 | 0.0968 | 0.3175 |
| LogReg (`A: All 442`) | 0.2002 | 0.0522 | 0.0984 | 0.3000 |
| **SVM (`D: RF Top-40`)** | **0.1932** | **0.0404** | **0.1176** | **0.3038** |
| LogReg (`D: RF Top-40`) | 0.1782 | 0.0340 | 0.1099 | 0.2535 |
| SVM (`A: All 442`) | 0.1656 | 0.0786 | 0.0000 | 0.3590 |
| RF (`D: RF Top-40`) | 0.1588 | 0.0960 | 0.0000 | 0.3030 |

*The total spread from #1 to #6 (`0.0416`) is comparable to or smaller than fold-to-fold standard deviations (`0.0340–0.0960`), so these top candidates are statistically indistinguishable on CV F1.*

**SMOTE Ablation (`SVM`, Variant D):**
- Without SMOTE: `Test Acc = 0.9331`, `Precision = 0.0000`, `Recall = 0.0000`, `F1 = 0.0000`, `ROC-AUC = 0.7032`
- With SMOTE (inside CV pipeline): `Test Acc = 0.7739`, `Precision = 0.1528`, `Recall = 0.5238`, `F1 = 0.2366`, `ROC-AUC = 0.7390`

## Key Findings

- **40 features vs all 442 (nuanced CV vs test comparison):** Dropping `32` sparse (`>40%` missing) and `116` constant sensors left `442` features. Restricting to the top `40` Random-Forest-selected sensors (`93.2%` fewer than raw `590`) performed **comparably to or slightly better than all `442` features on SVM** (`5`-fold CV F1: `0.1783` → `0.2022`; `5×3` repeated CV F1: `0.1656 ± 0.0786` → `0.1932 ± 0.0404`; test F1: `0.1600` → `0.2366`), but was **not better by CV F1 on Logistic Regression** (`5`-fold CV F1: `0.2096` → `0.1915`; `5×3` repeated CV F1: `0.2002 ± 0.0522` → `0.1782 ± 0.0340`; test F1: `0.1538` → `0.2062`) **or on Random Forest** (`5`-fold CV F1: `0.2233` → `0.2088`; test F1: `0.1622` → `0.1429`). For both SVM and Logistic Regression, reducing to `40` sensors eliminated the overfitting gap (`SVM: +0.0643 → -0.0045`; `LogReg: +0.1248 → -0.0014`).
- **Final model selection caveat:** `SVM (D: RF Top-40)` was selected by single-split test-set `F1 (fail)` (`0.2366`) with only `21` test failures; its CV F1 rank was **not first** (`5th/12` in `5`-fold CV at `0.2022`, `3rd/6` in `5×3` repeated CV at `0.1932 ± 0.0404`), and its margin over `LogReg (D: RF Top-40)` (`test F1 = 0.2062`, `repeated CV F1 = 0.1782 ± 0.0340`) is within noise. It is retained for its compact `40`-feature set, near-zero overfitting gap (`-0.0045`), and relatively simple standard pipeline with lower CV variance than `SVM (A)` and `RF (D)`.
- **Unsupervised PCA hurt performance:** Retaining `95%` variance (`158` components) dropped both Logistic Regression (`5`-fold CV F1: `0.2096 → 0.1865`; test F1: `0.1538 → 0.1091`; AUC: `0.6451 → 0.5547`) and SVM (`5`-fold CV F1: `0.1783 → 0.1701`; test F1: `0.1600 → 0.0800`; AUC: `0.5950 → 0.5493`) because high-variance noise masks rare defect patterns.
- **Accuracy alone is misleading:** Always predicting Pass yields `93.36%` accuracy on the full dataset (`93.31%` on the `314`-row test split); `XGBoost` hit `91.40%` accuracy while catching just `1/21` fails. On our single `21`-fail test split, `SVM (D: RF Top-40)` catches `11/21` fails (`52.4%` recall, `79.2%` specificity, `BER = 34.2%`), which is **comparable to (not better than)** the `33.5%–35.6%` `10`-fold CV baselines reported in `secom.names`.
- **Cross-method signal agreement:** `10` of the `40` RF-selected sensors (`F28`, `F59`, `F103`, `F122`, `F125`, `F129`, `F130`, `F180`, `F316`, `F510`) overlap with the `21` Benjamini–Hochberg FDR-significant (`q < 0.05`) Welch t-test features.
- **Limitations & next steps:** With only `104` total fails (`21` in test), single-unit flips shift recall by `4.76%` and `5×3` repeated CV std (`0.0340–0.0960`) spans the gaps between top models. Future work should add decision-threshold tuning (especially for `RF-D`, which achieved the highest `PR-AUC = 0.1925`), time-based CV to account for manufacturing drift, and cost-sensitive learning. Results can vary slightly across environments and library versions because the Random Forest-based feature selection is stochastic; the saved `models/best_model.pkl` reproduces the reported test numbers exactly.

## Resume Bullet

Built a leak-free yield classifier on UCI SECOM semiconductor data (590 noisy sensors, 6.6% fail rate) using an imblearn pipeline (median imputation, scaling, RF feature selection, SMOTE, GridSearchCV); showed 40 sensors perform comparably to the full 442-feature set (SVM: test F1 0.24, recall 52%, ROC-AUC 0.74) and that accuracy alone is misleading on imbalanced data.
