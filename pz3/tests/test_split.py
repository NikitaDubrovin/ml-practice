import random
import pandas as pd
import pytest
from split import run, SPLITS


def synth(path, units=12, seed=0, giant=False, rare=True):
    rng = random.Random(seed)
    rows = []
    for i in range(1, units + 1):
        unit = f"U{i:03d}"
        n = 400 if (giant and i == 1) else rng.randint(40, 120)
        for j in range(4):
            img = f"{unit}_img{j}"
            for k in range(max(1, n // 4)):
                crop = ["wheat", "weed_a", "weed_b"][k % 3]
                rows.append({"image_sha256": img, "file": img + ".jpg", "job": "1",
                             "unit": unit, "visit_date": "2025-05-01", "crop": crop,
                             "kind": "crop", "class": "crop__" + crop})
    if rare:
        rows.append({"image_sha256": "U001_img0", "file": "U001_img0.jpg", "job": "1",
                     "unit": "U001", "visit_date": "2025-05-01", "crop": "rare",
                     "kind": "crop", "class": "crop__rare"})
    pd.DataFrame(rows).to_csv(path, index=False)


def parts(out):
    return pd.concat([pd.read_csv(out / f"{s}.csv", dtype=str).assign(split=s) for s in SPLITS])


def test_no_leakage_and_totals(tmp_path):
    m = tmp_path / "m.csv"; synth(m)
    out = tmp_path / "out"; rep = run(m, out, seed=42)
    cat = parts(out)
    assert (cat.groupby("image_sha256")["split"].nunique() == 1).all()
    assert (cat.groupby("unit")["split"].nunique() == 1).all()
    assert len(cat) == len(pd.read_csv(m))
    assert rep["checks"]["shares_within_tolerance"]


def test_byte_determinism(tmp_path):
    m = tmp_path / "m.csv"; synth(m)
    a, b = tmp_path / "a", tmp_path / "b"
    run(m, a, seed=7); run(m, b, seed=7)
    for name in ("train.csv", "val.csv", "test.csv", "split_report.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_required_crops_in_val_and_test(tmp_path):
    m = tmp_path / "m.csv"; synth(m)
    out = tmp_path / "out"; rep = run(m, out, seed=1)
    assert rep["checks"]["required_crops_covered"]
    cat = parts(out)
    for crop in ("wheat", "weed_a", "weed_b"):
        assert {"val", "test"} <= set(cat[cat.crop == crop]["split"])


def test_rare_class_reported_with_reason(tmp_path):
    m = tmp_path / "m.csv"; synth(m)
    rep = run(m, tmp_path / "out", seed=3)
    rec = [c for c in rep["coverage"]["uncovered_classes"] if c["class"] == "crop__rare"]
    assert rec and "<3" in rec[0]["reason"]


def test_giant_unit_goes_to_train(tmp_path):
    m = tmp_path / "m.csv"; synth(m, giant=True)
    out = tmp_path / "out"; rep = run(m, out, seed=5)
    cat = parts(out)
    assert set(cat[cat.unit == "U001"]["split"]) == {"train"}
    assert rep["checks"]["shares_within_tolerance"]


def test_custom_ratios(tmp_path):
    m = tmp_path / "m.csv"; synth(m, units=20)
    rep = run(m, tmp_path / "out", seed=11, ratios=(0.6, 0.2, 0.2))
    assert rep["checks"]["shares_within_tolerance"]
    for s, t in zip(SPLITS, (60, 20, 20)):
        assert abs(rep["splits"][s]["object_share_pct"] - t) <= 3.0
