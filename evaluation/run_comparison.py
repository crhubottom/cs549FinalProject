#!/usr/bin/env python3
"""Compare every model in predictions/ and write tables + figures to results/.

Convention: each model saves its VALIDATION predictions as
    predictions/<model_name>_val.npy      shape [428, 12, 207]  (mph)
Any model dropped in that folder is picked up automatically.

Run:  python evaluation/run_comparison.py
      python evaluation/run_comparison.py --models linear_regression gru
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation import analysis as A  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="model names to include (default: all in predictions/)")
    ap.add_argument("--pred-dir", default=str(ROOT / "predictions"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    pred_dir, out = Path(args.pred_dir), Path(args.out_dir)
    out.mkdir(exist_ok=True)
    files = sorted(pred_dir.glob("*_val.npy"))
    preds = {f.name[: -len("_val.npy")]: np.load(f) for f in files}
    if args.models:
        preds = {k: v for k, v in preds.items() if k in args.models}
    if not preds:
        sys.exit(f"No *_val.npy files found in {pred_dir}. Run evaluation/save_baseline_predictions.py first.")

    val = A.load_validation()
    for n, p in preds.items():
        if np.isnan(p[val["mask4d"]]).any():
            sys.exit(f"{n}: NaN in predictions at valid entries -- fix before comparing.")

    overall = A.comparison_table(val, preds).round(4)
    overall.to_csv(out / "overall_metrics.csv")
    print("\nOverall validation metrics (masked):\n", overall.to_string(), sep="")

    for metric in ["MAE", "RMSE"]:
        A.horizon_comparison(val, preds, metric).round(4).to_csv(out / f"horizon_{metric.lower()}.csv")
    print("\nMAE by horizon:\n", A.horizon_comparison(val, preds).round(3).to_string(), sep="")

    for n, p in preds.items():
        A.metrics_by_sensor(val, p).round(4).to_csv(out / f"sensor_metrics_{n}.csv")
        A.metrics_by_hour(val, p).round(4).to_csv(out / f"hour_metrics_{n}.csv", index=False)
        A.metrics_by_speed_bin(val, p).round(4).to_csv(out / f"speed_bin_metrics_{n}.csv")
        A.plot_sensor_map(val, p, n, out / f"sensor_map_{n}.png")

    A.plot_horizon(val, preds, out / "horizon_mae.png")
    A.plot_by_hour(val, preds, out / "mae_by_hour.png")
    A.plot_speed_bins(val, preds, out / "mae_by_speed_bin.png")

    # one example forecast: first (sample, sensor) that is valid and has real traffic variation
    ok = np.argwhere(val["valid_mask"])
    spread = [np.ptp(val["Y"][i, :, s]) for i, s in ok[:5000:25]]
    i, s = ok[:5000:25][int(np.argmax(spread))]
    A.plot_sensor_example(val, preds, sensor=int(s), sample=int(i), out=out / "example_forecast.png")

    print(f"\nWrote tables and figures to {out}")


if __name__ == "__main__":
    main()
