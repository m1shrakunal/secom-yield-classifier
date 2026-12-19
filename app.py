"""SECOM Yield Checker: a small Flask app around models/best_model.pkl.

Run:  python app.py   then open http://127.0.0.1:5000
"""
import io
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

BASE = Path(__file__).parent
MODEL_PATH = BASE / "models" / "best_model.pkl"
CHIPS_PATH = BASE / "data" / "test_chips.csv"
MAX_ROWS = 5000


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def load_model():
    """Load the saved pipeline and print any warnings once at startup."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = joblib.load(MODEL_PATH)
    for w in caught:
        print(f"[model load warning] {w.category.__name__}: {w.message}")
    return loaded


model = load_model()
steps = dict(model.steps)
imputer, scaler, selector, svm = steps["imputer"], steps["scaler"], steps["selector"], steps["model"]

FEATURES = list(imputer.feature_names_in_)  # the 442 cleaned sensor columns
SELECTED = [FEATURES[i] for i in np.where(selector.get_support())[0]]  # the 40 RF-chosen sensors
SELECTED_IDX = [FEATURES.index(s) for s in SELECTED]

chips = pd.read_csv(CHIPS_PATH)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def analyze(df: pd.DataFrame):
    """Return (scores, z) for every row. Missing sensors/values -> training median."""
    X = df.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    filled = imputer.transform(X)
    z_all = scaler.transform(filled)
    scores = svm.decision_function(selector.transform(z_all))
    return scores, z_all[:, SELECTED_IDX]


def top_unusual(z_row, k=5):
    order = np.argsort(-np.abs(z_row))[:k]
    return [{"sensor": SELECTED[i], "z": round(float(z_row[i]), 2)} for i in order]


# Pre-score the held-out sample chips once at start-up.
_chip_scores, _chip_z = analyze(chips)


def chip_payload(pos: int):
    return {
        "chip_id": int(chips.loc[pos, "chip_id"]),
        "actual": int(chips.loc[pos, "true_label"]),
        "score": round(float(_chip_scores[pos]), 3),
        "unusual": top_unusual(_chip_z[pos]),
    }


# --------------------------------------------------------------------------
# Reading an uploaded file
# --------------------------------------------------------------------------
def read_upload(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValueError("The file is empty.")
    first = [ln for ln in text.splitlines() if ln.strip()][0]
    sep = "," if "," in first else (";" if ";" in first else r"\s+")
    engine = "c" if sep != r"\s+" else "python"
    kw = dict(sep=sep, engine=engine, na_values=["NaN", "nan", ""])

    df = pd.read_csv(io.StringIO(text), **kw)
    try:  # first "header" is a number -> file has no header (like raw secom.data)
        float(str(df.columns[0]))
        df = pd.read_csv(io.StringIO(text), header=None, **kw)
        df.columns = [f"F{i}" for i in range(df.shape[1])]
    except ValueError:
        pass
    return df


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.errorhandler(413)
def too_large(_err):
    return jsonify(error="File is too large. Please upload a file under 16 MB."), 413


@app.get("/")
def index():
    return render_template("index.html", n_sensors=len(SELECTED), n_chips=len(chips))


@app.get("/api/chip")
def api_chip():
    kind = request.args.get("kind", "any")
    pool = np.arange(len(chips))
    if kind == "fail":
        pool = pool[chips["true_label"].values == 1]
    elif kind == "pass":
        pool = pool[chips["true_label"].values == 0]
    return jsonify(chip_payload(int(np.random.choice(pool))))


@app.post("/api/predict")
def api_predict():
    f = request.files.get("file")
    if f is None:
        return jsonify(error="No file received."), 400
    try:
        df = read_upload(f.read())
    except Exception as e:  # bad CSV
        return jsonify(error=f"Could not read the file: {e}"), 400

    if len(df) == 0:
        return jsonify(error="The file has no data rows to score."), 400
    if len(df) > MAX_ROWS:
        return jsonify(error=f"File has {len(df)} rows; the limit is {MAX_ROWS}. Please upload fewer rows."), 400

    found = [s for s in SELECTED if s in df.columns]
    if len(found) < len(SELECTED) // 2:
        return jsonify(
            error=f"Only {len(found)} of the {len(SELECTED)} sensors the model needs were found. "
            "Columns must be named F0, F1, ... (same as secom.data), or be a headerless 590-column file."
        ), 400

    scores, z = analyze(df)
    actual = None
    for name in ("true_label", "actual", "label"):
        if name in df.columns:
            actual = pd.to_numeric(df[name], errors="coerce").values
            break

    rows = []
    for i in range(len(df)):
        if actual is None or np.isnan(actual[i]):
            a = None
        else:
            raw_a = int(actual[i])
            a = 0 if raw_a == -1 else raw_a
        rows.append({"row": i + 1, "score": round(float(scores[i]), 3), "actual": a, "unusual": top_unusual(z[i], 3)})
    return jsonify(rows=rows, missing=len(SELECTED) - len(found), total_sensors=len(SELECTED))


@app.get("/sample.csv")
def sample_csv():
    return send_file(CHIPS_PATH, mimetype="text/csv", as_attachment=True, download_name="sample_chips.csv")


if __name__ == "__main__":
    print("SECOM Yield Checker running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
