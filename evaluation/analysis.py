"""Validation metrics, horizon analysis, error analysis and plots.

All functions take predictions shaped [num_val_samples, 12, num_sensors] and
score them against validation.npz, using ONLY entries where valid_mask is True
(the same rule as starter_code/evaluate_validation.py).

Typical use:

    from evaluation.analysis import load_validation, metrics_by_horizon
    val = load_validation()
    table = metrics_by_horizon(val, y_pred)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from starter_code.load_data import load_split  # noqa: E402

HORIZON_MINUTES = [5 * (h + 1) for h in range(12)]  # h01 = 5 min ... h12 = 60 min

# Speed bins (mph) for congestion analysis, based on the TRUE speed.
# These cutoffs are a choice -- state them in the report if you keep them.
SPEED_BINS = [0, 30, 50, np.inf]
SPEED_LABELS = ["congested (<30)", "moderate (30-50)", "free-flow (>=50)"]


def load_validation() -> dict:
    """Validation arrays plus a 4-D valid mask and the target timestamps."""
    val = load_split("validation")
    H = val["Y"].shape[1]
    val["mask4d"] = np.repeat(val["valid_mask"][:, None, :], H, axis=1)
    return val


# ---------------------------------------------------------------- core metrics
def _score(y_true: np.ndarray, y_pred: np.ndarray, mape_epsilon: float = 1.0) -> dict:
    """MAE / RMSE / MAPE / count on 1-D arrays of valid entries."""
    if y_true.size == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "n": 0}
    err = y_pred - y_true
    keep = np.abs(y_true) >= mape_epsilon
    mape = np.mean(np.abs(err[keep] / y_true[keep])) * 100 if keep.any() else np.nan
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(mape),
        "n": int(y_true.size),
    }


def overall_metrics(val: dict, y_pred: np.ndarray) -> dict:
    _check(val, y_pred)
    m = val["mask4d"]
    return _score(val["Y"][m], y_pred[m])


def _check(val: dict, y_pred: np.ndarray) -> None:
    if y_pred.shape != val["Y"].shape:
        raise ValueError(f"y_pred shape {y_pred.shape} != validation Y shape {val['Y'].shape}")


# ------------------------------------------------------------ horizon analysis
def metrics_by_horizon(val: dict, y_pred: np.ndarray) -> pd.DataFrame:
    """One row per horizon h01..h12 (5..60 minutes)."""
    _check(val, y_pred)
    rows = []
    for h in range(val["Y"].shape[1]):
        m = val["mask4d"][:, h, :]
        s = _score(val["Y"][:, h, :][m], y_pred[:, h, :][m])
        rows.append({"horizon": f"h{h + 1:02d}", "minutes": HORIZON_MINUTES[h], **s})
    return pd.DataFrame(rows).set_index("horizon")


# -------------------------------------------------------------- error analysis
def metrics_by_sensor(val: dict, y_pred: np.ndarray) -> pd.DataFrame:
    """One row per sensor (index = positional sensor_index, 0-based)."""
    _check(val, y_pred)
    rows = []
    for s in range(val["Y"].shape[2]):
        m = val["mask4d"][:, :, s]
        rows.append({"sensor_index": s, "sensor_id": str(val["sensor_ids"][s]),
                     **_score(val["Y"][:, :, s][m], y_pred[:, :, s][m])})
    return pd.DataFrame(rows).set_index("sensor_index")


def _target_times(val: dict) -> pd.DatetimeIndex:
    """Timestamp of every predicted step: origin + (h+1)*5 min -> [N, 12]."""
    origins = pd.to_datetime(val["timestamps"])
    steps = pd.to_timedelta(np.arange(1, val["Y"].shape[1] + 1) * 5, unit="m")
    return origins.values[:, None] + steps.values[None, :]


def metrics_by_hour(val: dict, y_pred: np.ndarray) -> pd.DataFrame:
    """Error by hour of day of the TARGET time, split weekday / weekend."""
    _check(val, y_pred)
    t = pd.DatetimeIndex(_target_times(val).ravel())
    hour = t.hour.values.reshape(val["Y"].shape[:2])
    weekend = (t.dayofweek.values >= 5).reshape(val["Y"].shape[:2])
    rows = []
    for is_we, name in [(False, "weekday"), (True, "weekend")]:
        for hr in range(24):
            sel = (hour == hr) & (weekend == is_we)  # [N, 12]
            m = val["mask4d"] & sel[:, :, None]
            if m.any():
                rows.append({"day_type": name, "hour": hr, **_score(val["Y"][m], y_pred[m])})
    return pd.DataFrame(rows)


def metrics_by_speed_bin(val: dict, y_pred: np.ndarray, bins=SPEED_BINS, labels=SPEED_LABELS) -> pd.DataFrame:
    """Error grouped by the TRUE speed (congested vs free-flow).

    Note: grouping by true speed is fine for diagnosing where a model fails,
    but it is a diagnostic only -- you can't know the true speed at test time.
    """
    _check(val, y_pred)
    m = val["mask4d"]
    yt, yp = val["Y"][m], y_pred[m]
    cat = pd.cut(yt, bins=bins, labels=labels, right=False)
    rows = []
    for lab in labels:
        sel = np.asarray(cat == lab)
        rows.append({"speed_bin": lab, "share_%": 100 * sel.mean(), **_score(yt[sel], yp[sel])})
    return pd.DataFrame(rows).set_index("speed_bin")


# ----------------------------------------------------------- comparison tables
def comparison_table(val: dict, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Overall MAE / RMSE / MAPE for every model -> the report's main table."""
    return pd.DataFrame({name: overall_metrics(val, p) for name, p in preds.items()}).T[["MAE", "RMSE", "MAPE"]]


def horizon_comparison(val: dict, preds: dict[str, np.ndarray], metric: str = "MAE") -> pd.DataFrame:
    """Rows = horizons, columns = models."""
    return pd.DataFrame({name: metrics_by_horizon(val, p)[metric] for name, p in preds.items()})


# ----------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")  # no window needed; figures are saved to files
    import matplotlib.pyplot as plt
    return plt


def plot_horizon(val, preds: dict[str, np.ndarray], out: Path, metric: str = "MAE") -> None:
    plt = _plt()
    table = horizon_comparison(val, preds, metric)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in table.columns:
        ax.plot(HORIZON_MINUTES, table[name].values, marker="o", ms=4, label=name)
    ax.set_xlabel("Forecast horizon (minutes ahead)")
    ax.set_ylabel(f"{metric} (mph)")
    ax.set_title(f"Validation {metric} by forecast horizon")
    ax.set_xticks(HORIZON_MINUTES)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_by_hour(val, preds: dict[str, np.ndarray], out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, day in zip(axes, ["weekday", "weekend"]):
        for name, p in preds.items():
            t = metrics_by_hour(val, p)
            t = t[t.day_type == day]
            ax.plot(t.hour, t.MAE, marker="o", ms=3, label=name)
        ax.set_title(f"MAE by hour of day ({day})")
        ax.set_xlabel("Hour of day (target time)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("MAE (mph)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_speed_bins(val, preds: dict[str, np.ndarray], out: Path) -> None:
    plt = _plt()
    names = list(preds)
    tables = {n: metrics_by_speed_bin(val, p) for n, p in preds.items()}
    x = np.arange(len(SPEED_LABELS))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, n in enumerate(names):
        ax.bar(x + i * w - 0.4 + w / 2, tables[n]["MAE"].values, w, label=n)
    ax.set_xticks(x)
    ax.set_xticklabels(SPEED_LABELS)
    ax.set_ylabel("MAE (mph)")
    ax.set_title("Validation MAE by true traffic condition")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_sensor_map(val, y_pred: np.ndarray, name: str, out: Path) -> None:
    """Scatter of sensor locations coloured by that sensor's MAE."""
    plt = _plt()
    meta = pd.read_csv(ROOT / "data" / "sensor_metadata.csv")
    per_sensor = metrics_by_sensor(val, y_pred)
    meta = meta.set_index("sensor_index") if "sensor_index" in meta else meta
    meta.index = range(len(meta))  # positional index matches sensor_ids order
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sc = ax.scatter(meta["longitude"], meta["latitude"], c=per_sensor["MAE"].values,
                    cmap="viridis", s=30)
    fig.colorbar(sc, label="MAE (mph)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Per-sensor validation MAE: {name}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_sensor_example(val, preds: dict[str, np.ndarray], sensor: int, sample: int, out: Path) -> None:
    """History, truth and each model's 60-minute forecast for one sensor/sample."""
    plt = _plt()
    m = val["valid_mask"][sample, sensor]
    if not m:
        raise ValueError("That (sample, sensor) is masked as invalid; pick another.")
    fig, ax = plt.subplots(figsize=(8, 4))
    past = np.arange(-11, 1) * 5
    future = np.arange(1, 13) * 5
    ax.plot(past, val["X"][sample, :, sensor], "k-o", ms=3, label="history")
    ax.plot(future, val["Y"][sample, :, sensor], "k--o", ms=3, label="truth")
    for n, p in preds.items():
        ax.plot(future, p[sample, :, sensor], marker="o", ms=3, label=n)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Minutes relative to forecast origin")
    ax.set_ylabel("Speed (mph)")
    ax.set_title(f"Sensor {sensor}, sample {sample}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
