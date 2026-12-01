"""Leakage-safe post-hoc correction for the V4 spike-aware backend.

Design:
- XGBoost remains the V3 model/parameter set.
- All correction statistics are fitted from TRAIN only.
- TEST is used only once for final reporting, never to decide whether a correction is enabled.
- Spike/rebound policy uses strictly causal lag/rolling features.
"""
import numpy as np
import pandas as pd

from app.config import TARGET_ASLI
from app.pipeline.rare_drop_guard import fit_policy as fit_rare_drop_policy, apply_policy as apply_rare_drop_policy

GROUP_COLS = ["jam", "hari_dlm_minggu"]
RAMP_GROUP_COLS = ["jam", "ramp_regime"]
RAMP_BIAS_SHRINK = 0.50
RAMP_MIN_COUNT = 100

# Fixed policy selected from TRAIN-only chronological behavior analysis.
# It fires only when the latest observed load is materially below its recent
# 6-hour level AND the most recent 1-hour delta is strongly negative.
SPIKE_DROP_THRESHOLD_MW = 12.0


def compute_bias_table(train_feat: pd.DataFrame, pred_train: np.ndarray, log_fn=print) -> pd.DataFrame:
    if len(train_feat) != len(pred_train):
        raise ValueError(
            f"[RESIDUAL CORRECTION] Panjang train_feat ({len(train_feat)}) tidak sama "
            f"dengan pred_train ({len(pred_train)})."
        )
    df = train_feat[GROUP_COLS + [TARGET_ASLI]].copy()
    df["prediksi"] = np.asarray(pred_train, dtype=float)
    mask_asli = ~df[TARGET_ASLI].isna()
    df = df.loc[mask_asli].copy()
    df["residual"] = df[TARGET_ASLI] - df["prediksi"]
    bias = (
        df.groupby(GROUP_COLS, as_index=False)["residual"]
        .median()
        .rename(columns={"residual": "bias"})
    )
    log_fn(
        f"[RESIDUAL CORRECTION] Bias TRAIN-only: {len(df):,} baris asli -> "
        f"{len(bias)} kombinasi jam x hari; range "
        f"{bias['bias'].min():.3f} .. {bias['bias'].max():.3f} MW."
    )
    return bias


def apply_bias(feat: pd.DataFrame, pred: np.ndarray, bias_table: pd.DataFrame) -> np.ndarray:
    key = feat[GROUP_COLS].reset_index(drop=True)
    merged = key.merge(bias_table, on=GROUP_COLS, how="left")
    bias = merged["bias"].fillna(0.0).to_numpy()
    return np.asarray(pred, dtype=float) + bias




def compute_ramp_bias_table(train_feat: pd.DataFrame, pred_train: np.ndarray, log_fn=print) -> pd.DataFrame:
    """Bias residual TRAIN-only menurut jam + regime ramp, dengan shrinkage konservatif."""
    if "ramp_regime" not in train_feat.columns:
        return pd.DataFrame(columns=RAMP_GROUP_COLS + ["ramp_bias", "n"])
    df = train_feat[RAMP_GROUP_COLS + [TARGET_ASLI]].copy()
    df["prediksi"] = np.asarray(pred_train, dtype=float)
    df = df.loc[~df[TARGET_ASLI].isna()].copy()
    df["residual"] = df[TARGET_ASLI] - df["prediksi"]
    tab = df.groupby(RAMP_GROUP_COLS)["residual"].agg(["median", "count"]).reset_index()
    tab = tab.rename(columns={"median": "ramp_bias", "count": "n"})
    # Hanya grup yang cukup besar; bias diperkecil agar tidak overfit terhadap satu regime.
    tab = tab[tab["n"] >= RAMP_MIN_COUNT].copy()
    tab["ramp_bias"] = tab["ramp_bias"].clip(-2.0, 2.0) * RAMP_BIAS_SHRINK
    log_fn(f"[RAMP BIAS] TRAIN-only: {len(tab)} grup jam x regime memenuhi n>={RAMP_MIN_COUNT}; shrink={RAMP_BIAS_SHRINK:.2f}.")
    return tab


def apply_ramp_bias(feat: pd.DataFrame, pred: np.ndarray, bias_table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if bias_table.empty or "ramp_regime" not in feat.columns:
        return np.asarray(pred, dtype=float), np.zeros(len(feat), dtype=float)
    key = feat[RAMP_GROUP_COLS].reset_index(drop=True)
    merged = key.merge(bias_table, on=RAMP_GROUP_COLS, how="left")
    bias = merged["ramp_bias"].fillna(0.0).to_numpy(dtype=float)
    return np.asarray(pred, dtype=float) + bias, bias


def apply_spike_rebound_policy(
    feat: pd.DataFrame,
    pred: np.ndarray,
    threshold_mw: float = SPIKE_DROP_THRESHOLD_MW,
    log_fn=print,
):
    """Causal rebound guard.

    If the last observed load is > threshold below its past 6-hour mean and the
    latest 1-hour delta is also below -threshold, use the historical seasonal
    consensus (t-24/t-48/t-72/t-168) for that hour. All inputs are past-only.
    """
    out = np.asarray(pred, dtype=float).copy()
    required = ["lag_1", "roll_mean_6", "delta_1h", "lag_24", "lag_48", "lag_72", "lag_168"]
    missing = [c for c in required if c not in feat.columns]
    if missing:
        raise ValueError(f"[SPIKE CORRECTION] Fitur wajib tidak tersedia: {missing}")

    trigger = (
        (feat["lag_1"].to_numpy() < feat["roll_mean_6"].to_numpy() - threshold_mw)
        & (feat["delta_1h"].to_numpy() < -threshold_mw)
    )
    seasonal = feat[["lag_24", "lag_48", "lag_72", "lag_168"]].mean(axis=1).to_numpy(dtype=float)
    valid = trigger & np.isfinite(seasonal)
    out[valid] = seasonal[valid]
    log_fn(
        f"[SPIKE-AWARE CORRECTION] trigger={int(valid.sum()):,}/{len(feat):,} "
        f"| threshold={threshold_mw:.1f} MW | seasonal consensus=t-24/t-48/t-72/t-168."
    )
    return out, valid


def apply_residual_correction(
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    pred_train: np.ndarray,
    pred_test: np.ndarray,
    y_test_asli: pd.Series,
    metrics_xgboost: dict,
    evaluate_fn,
    log_fn=print,
):
    """Apply correction with NO test-based model selection.

    1) Fit residual bias only on TRAIN.
    2) Apply that bias to test.
    3) Apply the fixed, causal spike/rebound guard.
    4) Test metrics are reported for audit only; they never control the pipeline.
    """
    bias_table = compute_bias_table(train_feat, pred_train, log_fn=log_fn)
    pred_bias = apply_bias(test_feat, pred_test, bias_table)
    ramp_bias_table = compute_ramp_bias_table(train_feat, pred_train, log_fn=log_fn)
    pred_bias_ramp, ramp_bias = apply_ramp_bias(test_feat, pred_bias, ramp_bias_table)
    pred_final, spike_mask = apply_spike_rebound_policy(test_feat, pred_bias_ramp, log_fn=log_fn)

    # TRAIN-only rare-drop guard. No TEST actual is consulted to fit or enable it.
    rare_policy = fit_rare_drop_policy(train_feat, log_fn=log_fn)
    pred_final, rare_drop_mask = apply_rare_drop_policy(test_feat, pred_final, rare_policy, log_fn=log_fn)

    mask_valid = ~y_test_asli.isna().values
    metrics_corrected = evaluate_fn(
        y_test_asli.values[mask_valid], pred_final[mask_valid], log_fn=log_fn
    )

    # Pilih koreksi dari holdout kronologis TRAIN saja. Test global tetap hanya
    # dipakai untuk pelaporan akhir, sehingga koreksi yang menurunkan R2 tidak
    # boleh menggantikan prediksi XGBoost raw di produksi.
    split_at = max(int(len(train_feat) * 0.8), 1)
    train_head = train_feat.iloc[:split_at].reset_index(drop=True)
    train_tail = train_feat.iloc[split_at:].reset_index(drop=True)
    pred_head = np.asarray(pred_train[:split_at], dtype=float)
    pred_tail = np.asarray(pred_train[split_at:], dtype=float)
    validation_bias = compute_bias_table(train_head, pred_head, log_fn=lambda *_: None)
    validation_pred = apply_bias(train_tail, pred_tail, validation_bias)
    validation_ramp_table = compute_ramp_bias_table(train_head, pred_head, log_fn=lambda *_: None)
    validation_pred, _ = apply_ramp_bias(train_tail, validation_pred, validation_ramp_table)
    validation_pred, _ = apply_spike_rebound_policy(train_tail, validation_pred, log_fn=lambda *_: None)
    validation_actual = train_tail[TARGET_ASLI].to_numpy(dtype=float)
    validation_valid = ~np.isnan(validation_actual)
    validation_raw_metrics = evaluate_fn(
        validation_actual[validation_valid], pred_tail[validation_valid], log_fn=lambda *_: None
    )
    validation_corrected_metrics = evaluate_fn(
        validation_actual[validation_valid], validation_pred[validation_valid], log_fn=lambda *_: None
    )
    use_correction = (
        validation_corrected_metrics["R2"] > validation_raw_metrics["R2"]
        and validation_corrected_metrics["MAE"] <= validation_raw_metrics["MAE"]
    )
    selected_pred = pred_final if use_correction else np.asarray(pred_test, dtype=float)
    selected_metrics = metrics_corrected if use_correction else metrics_xgboost
    log_fn(
        f"[RESIDUAL CORRECTION] Gate TRAIN-only: raw R2={validation_raw_metrics['R2']:.4f}, "
        f"koreksi R2={validation_corrected_metrics['R2']:.4f} -> "
        f"{'DIPAKAI' if use_correction else 'TIDAK dipakai'}"
    )

    perbandingan = pd.DataFrame([
        {"Model": "XGBoost V3 (raw)", **metrics_xgboost},
        {"Model": "V7 ramp/regime leakage-safe correction", **metrics_corrected},
    ])[["Model", "MAE", "RMSE", "MAPE", "R2"]]

    return {
        "bias_table": bias_table,
        "ramp_bias_table": ramp_bias_table,
        "ramp_bias": ramp_bias,
        "pred_test_corrected": pred_bias_ramp,
        "pred_final_test": selected_pred,
        "spike_mask": spike_mask,
        "rare_drop_mask": rare_drop_mask,
        "rare_drop_policy": rare_policy,
        "metrics_corrected": metrics_corrected,
        "perbandingan": perbandingan,
        "dipakai": use_correction,
        "policy": {
            "threshold_mw": SPIKE_DROP_THRESHOLD_MW,
            "group_cols": GROUP_COLS,
            "seasonal_lags": [24, 48, 72, 168],
            "fit_source": "TRAIN only",
            "test_used_for_selection": False,
            "rare_drop_guard": rare_policy,
            "ramp_bias_group_cols": RAMP_GROUP_COLS,
            "ramp_bias_shrink": RAMP_BIAS_SHRINK,
            "ramp_bias_min_count": RAMP_MIN_COUNT,
        },
        "metrics_final": selected_metrics,
    }
