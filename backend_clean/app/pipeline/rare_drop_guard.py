"""TRAIN-only rare sudden-drop guard.

Purpose
-------
Handle rare one-hour downward shocks without reading TEST actuals. The guard
is intentionally conservative: it learns event patterns only from TRAIN and
only activates when the current causal feature signature has enough historical
support. If support is weak, the XGBoost/residual prediction is left untouched.

Important: this is NOT a way to force a known TEST point to a desired value.
The target timestamp's actual load is never read by this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_THRESHOLD_MW = -12.0
MIN_MATCHES = 5
MIN_DROP_MEDIAN_MW = -12.0
MAX_CORRECTION_MW = 8.0

# Fixed causal signature. All columns are available at t from t-1 and earlier.
FEATURE_RULES = {
    "lag1_vs_seasonal_max": -4.0,
    "delta1_abs_max": 5.0,
    "seasonal_spread_max": 8.0,
    "roll_std6_max": 4.5,
    "level_gap_z6_max": -1.0,
}


def _signature(df: pd.DataFrame) -> pd.Series:
    return (
        (df["lag1_vs_seasonal"] <= FEATURE_RULES["lag1_vs_seasonal_max"])
        & (df["delta_1h"].abs() <= FEATURE_RULES["delta1_abs_max"])
        & (df["seasonal_spread"] <= FEATURE_RULES["seasonal_spread_max"])
        & (df["roll_std_6"] <= FEATURE_RULES["roll_std6_max"])
        & (df["level_gap_z6"] <= FEATURE_RULES["level_gap_z6_max"])
    )


def fit_policy(train_feat: pd.DataFrame, log_fn=print) -> dict:
    """Fit only summary statistics from TRAIN.

    The event label is the next-hour actual change, but because this function
    is called on TRAIN only, no TEST/future actual is consulted.
    """
    req = ["beban_mw_asli", "lag_1", "lag1_vs_seasonal", "delta_1h",
           "seasonal_spread", "roll_std_6", "level_gap_z6"]
    missing = [c for c in req if c not in train_feat.columns]
    if missing:
        raise ValueError(f"[RARE DROP] fitur wajib tidak tersedia: {missing}")

    d = train_feat.copy()
    d["next_drop_mw"] = pd.to_numeric(d["beban_mw_asli"], errors="coerce") - pd.to_numeric(d["lag_1"], errors="coerce")
    event = d["next_drop_mw"] <= EVENT_THRESHOLD_MW
    sig = _signature(d)
    matched = d.loc[event & sig, "next_drop_mw"].dropna()

    enabled = len(matched) >= MIN_MATCHES and float(matched.median()) <= MIN_DROP_MEDIAN_MW
    median_drop = float(matched.median()) if len(matched) else 0.0
    # Never make the correction larger than the configured cap.
    correction = float(np.clip(median_drop, -MAX_CORRECTION_MW, 0.0)) if enabled else 0.0

    policy = {
        "enabled": bool(enabled),
        "fit_source": "TRAIN only",
        "test_actual_used": False,
        "event_threshold_mw": EVENT_THRESHOLD_MW,
        "min_matches": MIN_MATCHES,
        "matched_train_events": int(len(matched)),
        "matched_median_drop_mw": median_drop,
        "correction_mw": correction,
        "feature_rules": FEATURE_RULES,
    }
    log_fn(
        f"[RARE DROP] TRAIN-only fit | matched_events={len(matched)} | "
        f"median_drop={median_drop:.2f} MW | enabled={enabled} | correction={correction:.2f} MW"
    )
    return policy


def apply_policy(feat: pd.DataFrame, pred: np.ndarray, policy: dict, log_fn=print):
    out = np.asarray(pred, dtype=float).copy()
    required = list(FEATURE_RULES.keys())
    if not all(c in feat.columns for c in ["lag1_vs_seasonal", "delta_1h", "seasonal_spread", "roll_std_6", "level_gap_z6"]):
        return out, np.zeros(len(feat), dtype=bool)
    if not policy.get("enabled", False):
        return out, np.zeros(len(feat), dtype=bool)

    sig = _signature(feat).to_numpy(dtype=bool)
    correction = float(policy.get("correction_mw", 0.0))
    out[sig] = out[sig] + correction
    log_fn(f"[RARE DROP] applied={int(sig.sum()):,}/{len(feat):,} | correction={correction:.2f} MW")
    return out, sig
