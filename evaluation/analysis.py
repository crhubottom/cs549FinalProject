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


# =====================================================================
# Proposal-specific analysis: key horizons, rush-hour periods, and
# day-level bootstrap confidence intervals (validation has only 428
# samples = 19 days x 24 hours, so small MAE gaps can be noise).
# =====================================================================

# Horizons named in the proposal (index into the 12 steps).
KEY_HORIZONS = {"5 min": 0, "15 min": 2, "30 min": 5, "60 min": 11}

# Periods by hour of the TARGET time, [start, end). Night wraps midnight.
# These windows are a choice -- state them in the report.
PERIODS = {
    "AM peak (06-10)": (6, 10),
    "midday (10-15)": (10, 15),
    "PM peak (15-19)": (15, 19),
    "night (19-06)": (19, 6),
}

# Memorial Day 2012 falls inside the validation window; it is a weekday
# with weekend-like traffic, so by default it is counted as a weekend day.
HOLIDAYS = {pd.Timestamp("2012-05-28").date()}


def key_horizon_table(val: dict, preds: dict[str, np.ndarray], metric: str = "MAE") -> pd.DataFrame:
    """Rows = models, columns = 5/15/30/60 min plus the 60-min / 5-min growth ratio."""
    t = horizon_comparison(val, preds, metric).iloc[list(KEY_HORIZONS.values())]
    t.index = list(KEY_HORIZONS)
    out = t.T
    out["60/5 ratio"] = out["60 min"] / out["5 min"]
    return out


def _target_hour_and_weekend(val: dict, holidays_as_weekend: bool = True):
    """Hour of day and weekend flag for every predicted step, both shaped [N, 12]."""
    t = pd.DatetimeIndex(_target_times(val).ravel())
    shape = val["Y"].shape[:2]
    weekend = t.dayofweek.values >= 5
    if holidays_as_weekend and HOLIDAYS:
        weekend |= np.isin(t.date, list(HOLIDAYS))
    return t.hour.values.reshape(shape), weekend.reshape(shape)


def _in_period(hour: np.ndarray, start: int, end: int) -> np.ndarray:
    return (hour >= start) & (hour < end) if start < end else (hour >= start) | (hour < end)


def metrics_by_period(val: dict, y_pred: np.ndarray, holidays_as_weekend: bool = True) -> pd.DataFrame:
    """Weekday AM peak / midday / PM peak / night, plus weekend (all day)."""
    _check(val, y_pred)
    hour, weekend = _target_hour_and_weekend(val, holidays_as_weekend)
    groups = {f"weekday {name}": (~weekend) & _in_period(hour, *rng) for name, rng in PERIODS.items()}
    groups["weekend (all day)"] = weekend
    rows = []
    for name, sel in groups.items():
        m = val["mask4d"] & sel[:, :, None]
        rows.append({"period": name, **_score(val["Y"][m], y_pred[m])})
    return pd.DataFrame(rows).set_index("period")


def period_comparison(val: dict, preds: dict[str, np.ndarray], metric: str = "MAE") -> pd.DataFrame:
    """Rows = periods, columns = models."""
    return pd.DataFrame({n: metrics_by_period(val, p)[metric] for n, p in preds.items()})


# ------------------------------------------------------------- bootstrap
def _error_sums(val: dict, y_pred: np.ndarray, cat: np.ndarray | None = None, k: int = 1):
    """Per-sample absolute-error sums and valid counts, split into k categories.

    cat: int array [N, 12] assigning each (sample, horizon) to a category
    (e.g. horizon index or hour of day). Returns S, C shaped [N, k].
    """
    m = val["mask4d"]
    err = np.where(m, np.abs(np.nan_to_num(val["Y"]) - np.nan_to_num(y_pred)), 0.0).sum(axis=2)  # [N, 12]
    cnt = m.sum(axis=2).astype(float)
    n = err.shape[0]
    if cat is None:
        cat = np.zeros(err.shape, dtype=int)
    rows = np.broadcast_to(np.arange(n)[:, None], err.shape)
    S, C = np.zeros((n, k)), np.zeros((n, k))
    np.add.at(S, (rows, cat), err)
    np.add.at(C, (rows, cat), cnt)
    return S, C


def _day_weights(val: dict, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap weights [n_boot, N]: resample whole days (forecast-origin date)."""
    days = pd.to_datetime(val["timestamps"]).normalize()
    codes, uniq = pd.factorize(days)
    g = len(uniq)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, g, size=(n_boot, g))
    w_day = np.zeros((n_boot, g))
    np.add.at(w_day, (np.arange(n_boot)[:, None], draws), 1.0)
    return w_day[:, codes]


def _boot_mae(W: np.ndarray, S: np.ndarray, C: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ S) / (W @ C)  # [n_boot, k]


def bootstrap_mae(val: dict, preds: dict[str, np.ndarray], n_boot: int = 2000,
                  seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Overall MAE with a day-level bootstrap confidence interval for every model."""
    W = _day_weights(val, n_boot, seed)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = {}
    for name, p in preds.items():
        _check(val, p)
        S, C = _error_sums(val, p)
        b = _boot_mae(W, S, C)[:, 0]
        rows[name] = {"MAE": S.sum() / C.sum(), "ci_low": np.percentile(b, lo), "ci_high": np.percentile(b, hi)}
    return pd.DataFrame(rows).T


def paired_bootstrap(val: dict, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000,
                     seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """MAE(b) - MAE(a), overall and per horizon, with a paired day-level bootstrap.

    Both models are scored on the SAME resampled days, so day-to-day
    difficulty cancels out. Negative diff = model b is better.
    'share_b_better' = fraction of resamples in which b has lower MAE.
    """
    _check(val, pred_a)
    _check(val, pred_b)
    W = _day_weights(val, n_boot, seed)
    hcat = np.broadcast_to(np.arange(val["Y"].shape[1]), val["Y"].shape[:2])
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for label, cat, k, names in [("overall", None, 1, ["overall"]),
                                 ("horizon", hcat, 12, [f"h{h + 1:02d}" for h in range(12)])]:
        Sa, Ca = _error_sums(val, pred_a, cat, k)
        Sb, Cb = _error_sums(val, pred_b, cat, k)
        d = _boot_mae(W, Sb, Cb) - _boot_mae(W, Sa, Ca)
        point = Sb.sum(0) / Cb.sum(0) - Sa.sum(0) / Ca.sum(0)
        for j, nm in enumerate(names):
            rows.append({"slice": nm, "diff_b_minus_a": point[j],
                         "ci_low": np.nanpercentile(d[:, j], lo), "ci_high": np.nanpercentile(d[:, j], hi),
                         "share_b_better": float(np.mean(d[:, j] < 0))})
    return pd.DataFrame(rows).set_index("slice")


def difference_by_hour(val: dict, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000,
                       seed: int = 0, level: float = 0.95, holidays_as_weekend: bool = True) -> pd.DataFrame:
    """MAE(b) - MAE(a) for each hour of day, weekday and weekend, with bootstrap CIs.

    Use with a = standard GRU, b = temporal GRU to test the proposal's
    hypothesis that time features help most during recurring rush hours.
    Each (hour, day type) cell rests on only ~5-14 days, so expect wide CIs.
    """
    hour, weekend = _target_hour_and_weekend(val, holidays_as_weekend)
    cat = hour + 24 * weekend.astype(int)
    W = _day_weights(val, n_boot, seed)
    Sa, Ca = _error_sums(val, pred_a, cat, 48)
    Sb, Cb = _error_sums(val, pred_b, cat, 48)
    with np.errstate(invalid="ignore", divide="ignore"):
        point = Sb.sum(0) / Cb.sum(0) - Sa.sum(0) / Ca.sum(0)
    d = _boot_mae(W, Sb, Cb) - _boot_mae(W, Sa, Ca)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    rows = []
    for j in range(48):
        if Ca[:, j].sum() == 0:
            continue
        rows.append({"day_type": "weekend" if j >= 24 else "weekday", "hour": j % 24,
                     "diff_b_minus_a": point[j],
                     "ci_low": np.nanpercentile(d[:, j], lo), "ci_high": np.nanpercentile(d[:, j], hi),
                     "share_b_better": float(np.nanmean(d[:, j] < 0))})
    return pd.DataFrame(rows)


# --------------------------------------------------------- new plots
def plot_bootstrap_ci(table: pd.DataFrame, out: Path, level: float = 0.95) -> None:
    """Dot + interval per model, sorted best to worst (from bootstrap_mae)."""
    plt = _plt()
    t = table.sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.6))
    y = np.arange(len(t))
    ax.errorbar(t["MAE"], y, xerr=[t["MAE"] - t["ci_low"], t["ci_high"] - t["MAE"]],
                fmt="o", color="C0", ecolor="0.4", capsize=3)
    for yi, v in zip(y, t["MAE"]):
        ax.annotate(f"{v:.3f}", (v, yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.set_ylim(-0.6, len(t) - 0.3)
    ax.set_xlabel("Validation MAE (mph)")
    ax.set_title(f"Overall MAE with {int(level * 100)}% day-level bootstrap interval")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_hour_difference(diff: pd.DataFrame, name_a: str, name_b: str, out: Path) -> None:
    """Bars of MAE(b) - MAE(a) by hour (weekday | weekend), rush hours shaded."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, day in zip(axes, ["weekday", "weekend"]):
        t = diff[diff.day_type == day]
        if day == "weekday":
            for nm, (s, e) in PERIODS.items():
                if "peak" in nm:
                    ax.axvspan(s - 0.5, e - 0.5, color="0.92", zorder=0)
        colors = ["C2" if v < 0 else "C3" for v in t.diff_b_minus_a]
        ax.bar(t.hour, t.diff_b_minus_a, color=colors, zorder=2)
        ax.errorbar(t.hour, t.diff_b_minus_a,
                    yerr=[t.diff_b_minus_a - t.ci_low, t.ci_high - t.diff_b_minus_a],
                    fmt="none", ecolor="0.3", capsize=2, lw=0.8, zorder=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{day}" + (" (grey = AM/PM peak)" if day == "weekday" else ""))
        ax.set_xlabel("Hour of day (target time)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"MAE({name_b}) - MAE({name_a})  (mph)")
    fig.suptitle(f"Below zero = {name_b} better than {name_a}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# =====================================================================
# Traffic-change regimes and skill over persistence
# =====================================================================

# A (sample, sensor) window is labelled by comparing the LAST observed input
# speed with the TRUE future path. Diagnostic only (uses the true future).
# Thresholds are a choice -- state them in the report.
REGIME_CHANGE_MPH = 15.0      # drop / rise needed to count as a transition
REGIME_CONGESTED_MPH = 40.0   # stable windows below this are "stable congested"
REGIME_LABELS = ["slowdown (congestion forming)", "recovery (congestion clearing)",
                 "stable congested", "stable free-flow"]


def regime_labels(val: dict, change: float = REGIME_CHANGE_MPH,
                  congested: float = REGIME_CONGESTED_MPH) -> np.ndarray:
    """Label each (sample, sensor) with a regime index (see REGIME_LABELS); -1 = unknown."""
    X, Y = val["X"], val["Y"]
    last = X[:, -1, :]
    # if the last reading is missing, fall back to the mean of the last 3
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        last = np.where(np.isnan(last), np.nanmean(X[:, -3:, :], axis=1), last)
        y_min, y_max, y_mean = np.nanmin(Y, axis=1), np.nanmax(Y, axis=1), np.nanmean(Y, axis=1)
    drop, rise = last - y_min, y_max - last
    lab = np.full(last.shape, -1, dtype=int)
    ok = ~np.isnan(last) & ~np.isnan(y_mean)
    slow = ok & (drop >= change) & (drop >= rise)
    rec = ok & (rise >= change) & (rise > drop)
    stable = ok & ~slow & ~rec
    lab[slow], lab[rec] = 0, 1
    lab[stable & (y_mean < congested)] = 2
    lab[stable & (y_mean >= congested)] = 3
    return lab


def metrics_by_regime(val: dict, y_pred: np.ndarray) -> pd.DataFrame:
    _check(val, y_pred)
    lab = regime_labels(val)
    valid = val["valid_mask"]
    rows = []
    for i, name in enumerate(REGIME_LABELS):
        sel = valid & (lab == i)
        m = np.repeat(sel[:, None, :], val["Y"].shape[1], axis=1)
        rows.append({"regime": name, "share_%": 100 * sel.sum() / valid.sum(),
                     **_score(val["Y"][m], y_pred[m])})
    return pd.DataFrame(rows).set_index("regime")


def regime_comparison(val: dict, preds: dict[str, np.ndarray], metric: str = "MAE") -> pd.DataFrame:
    t = {n: metrics_by_regime(val, p)[metric] for n, p in preds.items()}
    out = pd.DataFrame(t)
    out.insert(0, "share_%", metrics_by_regime(val, next(iter(preds.values())))["share_%"])
    return out


def skill_vs_persistence(val: dict, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """Percent MAE reduction relative to persistence, per horizon (positive = better)."""
    persist = np.repeat(val["X"][:, -1:, :], val["Y"].shape[1], axis=1)
    base = metrics_by_horizon(val, np.nan_to_num(persist))["MAE"]
    t = horizon_comparison(val, {n: p for n, p in preds.items() if n != "persistence"})
    return t.apply(lambda col: 100 * (1 - col / base))


def plot_skill(skill: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in skill.columns:
        ax.plot(HORIZON_MINUTES, skill[name].values, marker="o", ms=4, label=name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Forecast horizon (minutes ahead)")
    ax.set_ylabel("MAE improvement over persistence (%)")
    ax.set_title("Skill over 'repeat the last reading' by horizon")
    ax.set_xticks(HORIZON_MINUTES)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_regimes(table: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    models = [c for c in table.columns if c != "share_%"]
    x = np.arange(len(table))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, n in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, table[n].values, w, label=n)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}\n({s:.1f}% of windows)" for r, s in zip(table.index, table["share_%"])], fontsize=8)
    ax.set_ylabel("MAE (mph)")
    ax.set_title(f"Validation MAE by traffic regime (transition = change >= {REGIME_CHANGE_MPH:.0f} mph within 60 min)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
