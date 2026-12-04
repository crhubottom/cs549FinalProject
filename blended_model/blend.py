#!/usr/bin/env python3
"""Final model: per-horizon blend of per-sensor linear regression and the temporal GRU.

Why: the horizon analysis shows linear regression is the most accurate model at
5-10 minutes (it extrapolates the latest reading), while the GRU is far better
from 15 minutes on and its error grows much more slowly. Blending them with a
separate weight per horizon keeps the best of each.

    pred[h] = w[h] * linear_regression[h] + (1 - w[h]) * gru_temporal[h]

Honest evaluation: weights are chosen by leave-one-DAY-out cross-validation on
the 19 validation days (pick w on 18 days, score the held-out day). The
reported "CV MAE" never uses a day's labels to choose that day's weights.
Final weights for the test submission are then fit on all validation days.

Inputs (validation predictions in mph, shape [428, 12, 207]):
    predictions/gru_temporal_val.npy    from enhanced_gru.predict (tod, seed 123)
    predictions/gru_temporal_test.npy   same checkpoint, --split test_features
Linear regression is refit here from the provided baseline code (fast).

Run:  python blended_model/blend.py            (writes predictions + results)
      python blended_model/blend.py --submission   (also writes the test CSV)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter_code.load_data import load_split  # noqa: E402
from starter_code.evaluate_validation import evaluate_predictions  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402
from baselines.baseline_1_linear_regression import fit_per_sensor_models, predict_per_sensor  # noqa: E402

GRID = np.round(np.linspace(0.0, 1.0, 21), 2)  # candidate weights on linear regression


def _abs_err_sums(Y, mask, P):
    """Per-sample, per-horizon sums of |error| over valid sensors -> [N, 12]."""
    return np.where(mask, np.abs(np.nan_to_num(Y) - P), 0.0).sum(axis=2)


def choose_weights(err_by_w: np.ndarray, cnt: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Best grid weight per horizon using only the given sample rows.

    err_by_w: [len(GRID), N, 12] abs-error sums for each candidate weight.
    """
    mae = err_by_w[:, rows].sum(axis=1) / cnt[rows].sum(axis=0)  # [len(GRID), 12]
    return GRID[np.argmin(mae, axis=0)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gru", default="gru_temporal", help="GRU prediction name in predictions/")
    ap.add_argument("--submission", action="store_true", help="also write the leaderboard CSV")
    args = ap.parse_args()

    pred_dir, out_dir = ROOT / "predictions", ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    train, val, test = load_split("train"), load_split("validation"), load_split("test_features")
    print("Fitting per-sensor linear regression on train ...")
    lr_models = fit_per_sensor_models(train["X"], train["Y"], train["valid_mask"])
    lr_val, lr_test = predict_per_sensor(lr_models, val["X"]), predict_per_sensor(lr_models, test["X"])
    gru_val = np.load(pred_dir / f"{args.gru}_val.npy")

    Y = val["Y"]
    H = Y.shape[1]
    mask = np.repeat(val["valid_mask"][:, None, :], H, axis=1)
    cnt = mask.sum(axis=2).astype(float)  # [N, 12]
    err_by_w = np.stack([_abs_err_sums(Y, mask, w * lr_val + (1 - w) * gru_val) for w in GRID])

    # ---- leave-one-day-out cross-validation on validation days
    days = pd.to_datetime(val["timestamps"]).normalize()
    codes, uniq = pd.factorize(days)
    oof = np.empty_like(gru_val)
    fold_w = []
    for d in range(len(uniq)):
        held, rest = codes == d, codes != d
        w = choose_weights(err_by_w, cnt, rest)
        fold_w.append(w)
        oof[held] = w[None, :, None] * lr_val[held] + (1 - w[None, :, None]) * gru_val[held]

    print("\nHonest (leave-one-day-out) validation score of the blend:")
    cv = evaluate_predictions(oof)
    print("\nGRU alone, for reference:")
    gru_m = evaluate_predictions(gru_val)

    # ---- final weights on all validation days -> validation + test predictions
    w_final = choose_weights(err_by_w, cnt, np.ones(len(codes), dtype=bool))
    wv = w_final[None, :, None]
    blend_val = wv * lr_val + (1 - wv) * gru_val
    np.save(pred_dir / "blend_lr_gru_val.npy", oof.astype(np.float32))  # honest OOF version for analysis
    np.save(pred_dir / "linear_regression_test.npy", lr_test)

    fw = np.array(fold_w)
    weights = pd.DataFrame({
        "horizon": [f"h{h + 1:02d}" for h in range(H)],
        "minutes": [5 * (h + 1) for h in range(H)],
        "weight_linear_regression": w_final,
        "weight_gru": 1 - w_final,
        "cv_weight_min": fw.min(axis=0),
        "cv_weight_max": fw.max(axis=0),
    })
    weights.to_csv(out_dir / "blend_weights.csv", index=False)
    print("\nPer-horizon weights (fit on all validation days):\n", weights.to_string(index=False), sep="")

    summary = {
        "gru": args.gru,
        "gru_val_MAE": gru_m["MAE"],
        "blend_cv_MAE_leave_one_day_out": cv["MAE"],
        "blend_cv_RMSE": cv["RMSE"],
        "blend_cv_MAPE": cv["MAPE"],
        "blend_in_sample_MAE_optimistic": float(np.abs(Y[mask] - blend_val[mask]).mean()),
        "weights_linear_regression": w_final.tolist(),
    }
    json.dump(summary, open(out_dir / "blend_summary.json", "w"), indent=2)

    if args.submission:
        gru_test = np.load(pred_dir / f"{args.gru}_test.npy")
        wt = w_final[None, :, None]
        blend_test = (wt * lr_test + (1 - wt) * gru_test).astype(np.float32)
        np.save(pred_dir / "blend_lr_gru_test.npy", blend_test)
        build_submission(blend_test, out_path=ROOT / "blended_model" / "blend_submission.csv")


if __name__ == "__main__":
    main()
