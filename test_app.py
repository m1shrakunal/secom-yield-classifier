"""Tests for the SECOM Yield Checker Flask app using Flask's test client."""
import io
from pathlib import Path

import pytest

from app import MAX_ROWS, app

TEST_CHIPS_PATH = Path(__file__).parent / "data" / "test_chips.csv"


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_upload_test_chips_reproduces_metrics(client):
    with open(TEST_CHIPS_PATH, "rb") as f:
        res = client.post(
            "/api/predict",
            data={"file": (f, "test_chips.csv")},
            content_type="multipart/form-data",
        )
    assert res.status_code == 200
    rows = res.get_json()["rows"]
    assert len(rows) == 314

    flagged = [r for r in rows if r["score"] > 0]
    real_fails = [r for r in rows if r["actual"] == 1]
    caught = [r for r in real_fails if r["score"] > 0]
    correct = sum(1 for r in rows if (1 if r["score"] > 0 else 0) == r["actual"])

    assert len(flagged) == 72
    assert len(real_fails) == 21
    assert len(caught) == 11
    assert round(correct / len(rows), 4) == 0.7739


def test_upload_wrong_columns_returns_400(client):
    bad_csv = b"col_a,col_b,col_c\n1,2,3\n4,5,6\n"
    res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(bad_csv), "wrong.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert "sensors" in res.get_json()["error"].lower()


def test_upload_over_max_rows_returns_400(client):
    n_rows = MAX_ROWS + 1
    header = "F16,F21\n"
    body = "".join("1.0,2.0\n" for _ in range(n_rows))
    big_csv = (header + body).encode("utf-8")

    res = client.post(
        "/api/predict",
        data={"file": (io.BytesIO(big_csv), "too_many_rows.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert f"File has {n_rows} rows; the limit is {MAX_ROWS}. Please upload fewer rows." == res.get_json()["error"]
