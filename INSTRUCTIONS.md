# SECOM Yield Checker — User Instructions

## 1. What this app is

This app is a simple demo screening aid for the SECOM semiconductor chip Pass/Fail model. It reads inline sensor measurements for a chip (or a batch of chips in a CSV file) and flags which ones deserve a second look as **Likely FAIL** or **Likely PASS**—it is **not** a final pass/fail verdict.

Live app: https://secom-yield-checker.onrender.com

## 2. How to use it

- **(a) "Try a chip" buttons:** Click **Random chip**, **A chip that really failed**, or **A chip that really passed** to inspect one held-out test chip. You will see the verdict badge, a decision-score meter, the 5 most unusual sensors (z-score bars showing standard deviations from normal), and an **Actual result** box revealing whether the model caught a real fail, raised a false alarm, missed a real fail, or got a pass right.
- **(b) Uploading a CSV:** Drag and drop a CSV file into the upload box (or click **Choose file**). You will see summary counts (chips scored, flagged as Fail, and real fails caught if your file has a `true_label` column), a results table with the **show only flagged rows** filter, and a **Download results (CSV)** button.
- **(c) Alert-threshold slider:** Leave it at **`0.00`** (the model's default). Lowering the threshold flags more chips so you catch more real fails, but it also raises more false alarms; raising it cuts false alarms, but misses more real fails. This slider is only for understanding that trade-off—not for tuning the model on the test chips.
- **(d) "How far can you trust it?" card:** Read this card at the bottom of the page before drawing conclusions from any prediction. It shows the honest held-out test-set scores (`52%` recall, `15%` precision, `0.74` ROC-AUC, `77%` accuracy) and reminds you that `61` of the `72` flags on the test set were false alarms.

## 3. Which files to use

Use the ready-made files in the `sample_files/` folder to try the upload feature. Every result below was verified directly against `/api/predict` at the default threshold (`0.00`):

| File | Rows | Real fails inside | Exact result at threshold `0` |
| :--- | ---: | ---: | :--- |
| `sample_files/sample_30_mixed.csv` | `30` | `6` | HTTP `200` — **`10` flagged** (`3` real fails caught, `7` false alarms) |
| `sample_files/sample_only_fails_21.csv` | `21` | `21` | HTTP `200` — **`11` flagged** (`11` of `21` caught, `0` false alarms) |
| `sample_files/sample_only_pass_10.csv` | `10` | `0` | HTTP `200` — **`2` flagged** (`0` real fails caught, `2` false alarms) |
| `sample_files/wrong_columns.csv` | `2` | — | HTTP `400` — `"Only 0 of the 40 sensors the model needs were found. Columns must be named F0, F1, ... (same as secom.data), or be a headerless 590-column file."` |

You can also click **Download a sample file** inside the app to get `data/test_chips.csv` (`314` held-out test chips: **`72` flagged**, **`11` of `21` real fails caught**, `61` false alarms, accuracy **`0.7739`**).

## 4. Which files NOT to upload (and why)

- **Raw `secom.data`:** It is a headerless `1,567`-row file that includes chips the model was trained on, so the results will look better than they really are.
- **`sensor-data.csv`:** Do not upload it for the same reason—it mixes training chips with test chips, giving overly optimistic numbers.
- **Data from any other factory or dataset:** The model only understands SECOM's specific `40` sensor signals and scales; outputs on other datasets are meaningless.
- **Files over `5,000` rows or `16 MB`:** The server rejects them cleanly with an error instead of scoring or truncating them.

## 5. Which files you do NOT need to download

If you just want to try the web app, you do **not** need to download `models/best_model.pkl`, `Capstone2_Semiconductor.ipynb`, or the raw SECOM files (`secom.data`, `secom_labels.data`, `secom.names`). Those files are only for people reproducing the training notebook or running the project locally from GitHub.

## 6. Known problems and limits

- **Free Render sleep delay:** On Render's free tier, the app goes to sleep after about `15` minutes of inactivity. The very first load can take `30–60` seconds—open the link once beforehand if you plan to demo it live.
- **Many false alarms:** On the `314` held-out test chips, recall is **`52%` (`11/21`)** and precision is **`15%`** (`61` false alarms out of `72` flags).
- **Small test set:** There are only `21` real fails in the held-out test set, so every single chip flips recall by about `4.8` percentage points—treat percentages as rough estimates.
- **Selection optimism:** The final model was picked using the same held-out test set (its CV F1 rank was not first), so the reported test numbers may be slightly optimistic.
- **SECOM-only input:** The model cannot generalize to non-SECOM factories, tools, or sensors.
- **Column-name error:** Seeing `"Only 0 of the 40 sensors the model needs were found..."` means your CSV columns are not named `F0, F1, ...` (or the file is not a headerless `590`-column SECOM file).

## 7. Troubleshooting

| Error or symptom | What it means | What to do |
| :--- | :--- | :--- |
| `Only X of the 40 sensors the model needs were found...` | Fewer than half (`20`) of the required sensor columns (`F16`, `F21`, …) were found. | Rename columns to `F0, F1, ...` matching `secom.data`, or upload one of the files in `sample_files/`. |
| `File has N rows; the limit is 5000. Please upload fewer rows.` | Your CSV exceeds the `5,000`-row upload limit. | Split your file into smaller batches of `5,000` rows or fewer and upload one batch at a time. |
| `Could not read the file: The file is empty.` | The uploaded file had no text or only whitespace. | Check that you saved and selected the right CSV file, then try again. |
| App takes a long time on first load | Render's free instance woke up from idle sleep (after ~`15` minutes). | Wait up to a minute and refresh; later requests are fast. |

## 8. Run locally and run tests

Make sure you use **Python 3.11 or newer** and **`scikit-learn==1.8.0`** (pinned in `requirements-app.txt`, required to load `models/best_model.pkl` cleanly without version-mismatch errors).

**Start the app locally:**

```bash
pip install -r requirements-app.txt
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

**Run the tests** (`pytest` is intentionally not included in `requirements-app.txt`):

```bash
pip install pytest
pytest test_app.py
```
