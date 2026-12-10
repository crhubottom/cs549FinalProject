#!/usr/bin/env python3
"""tuning sweep for the standard GRU. saves to tuning_results.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from standard_gru.train import parse_args as parse_train_args, train_model

SWEEP = [
    ("gru_h128_l2_base", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.1"]),
    ("tune_h64_l2", ["--hidden-size", "64", "--num-layers", "2", "--dropout", "0.1"]),
    ("tune_h256_l2_s42", ["--hidden-size", "256", "--num-layers", "2", "--dropout", "0.1", "--seed", "42"]),
    ("tune_h256_l2_s123", ["--hidden-size", "256", "--num-layers", "2", "--dropout", "0.1", "--seed", "123"]),
    ("tune_h256_l2_s999", ["--hidden-size", "256", "--num-layers", "2", "--dropout", "0.1", "--seed", "999"]),
    ("tune_h128_l1", ["--hidden-size", "128", "--num-layers", "1"]),
    ("tune_h256_l1_s42", ["--hidden-size", "256", "--num-layers", "1", "--seed", "42"]),
    ("tune_h256_l1_s123", ["--hidden-size", "256", "--num-layers", "1", "--seed", "123"]),
    ("tune_h256_l1_s999", ["--hidden-size", "256", "--num-layers", "1", "--seed", "999"]),
    ("tune_lr3e4", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.1", "--lr", "3e-4"]),
    ("tune_lr3e3", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.1", "--lr", "3e-3"]),
    ("tune_drop02", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.2"]),
    ("tune_bs128", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.1", "--batch-size", "128"]),
    ("tune_wd1e4", ["--hidden-size", "128", "--num-layers", "2", "--dropout", "0.1", "--weight-decay", "1e-4"]),
]


def main():
    ap = argparse.ArgumentParser(description="Run standard GRU tuning sweep.")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = []
    for name, flags in SWEEP:
        res_file = ROOT / "outputs" / name / "results.json"
        if res_file.exists() and not args.overwrite:
            print(f"Skipping {name} (already exists).")
            with open(res_file, encoding="utf-8") as f:
                res = json.load(f)
        else:
            train_args = parse_train_args(flags + ["--name", name, "--device", args.device, "--skip-submission"])
            res = train_model(train_args)

        cfg, val = res["config"], res["validation"]
        rows.append({
            "run": name,
            "hidden": cfg["hidden_size"],
            "layers": cfg["num_layers"],
            "lr": cfg["lr"],
            "dropout": cfg["dropout"],
            "batch_size": cfg["batch_size"],
            "weight_decay": cfg["weight_decay"],
            "seed": cfg["seed"],
            "val_mae": round(val["MAE"], 4),
            "val_rmse": round(val["RMSE"], 4),
        })

    rows.sort(key=lambda r: r["val_mae"])
    out_csv = ROOT / "standard_gru" / "tuning_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nTuning summary (sorted by val MAE):")
    for r in rows:
        print(f"  {r['run']:20s}  MAE={r['val_mae']:.4f}  RMSE={r['val_rmse']:.4f}")
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
