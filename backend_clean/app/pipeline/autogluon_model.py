"""AUTOGLUON -- MODEL PEMBANDING/ENSEMBLE (BARU, ADITIF).

Modul ini TIDAK mengubah app/pipeline/model.py sama sekali. XGBoost tetap satu-satunya
model yang dipakai untuk forecast rekursif per-jam (app/pipeline/forecast.py) dan untuk
seluruh endpoint yang sudah ada.

AutoGluon di sini dipakai untuk:
1. Melatih & meng-stack banyak model sekaligus (LightGBM, CatBoost, XGBoost, Random
   Forest, Extra Trees, Neural Net, KNN, dst) -- AutoGluon otomatis mencari kombinasi/
   ensemble terbaik lewat validasi internal (bagged k-fold / holdout dari TRAIN saja).
2. Dibandingkan head-to-head (MAE/RMSE/MAPE/R2 di test set) dengan XGBoost V7 + residual
   correction yang sudah ada, TANPA test set pernah dipakai untuk fit/tuning AutoGluon --
   prinsipnya identik dengan cara XGBoost dievaluasi di app/pipeline/model.py.

Dipanggil dari app/pipeline/runner.py sebagai tahap opsional (dikontrol oleh
cfg["autogluon_enabled"]) dan dibungkus try/except di sana, jadi kalau library belum
terpasang atau training gagal/timeout, pipeline utama (XGBoost) tetap berjalan normal.
"""
import time

import numpy as np
import pandas as pd

from app.config import TARGET


def train_autogluon(train_feat: pd.DataFrame, feature_cols: list, target: str = TARGET,
                     time_limit: int = 300, presets: str = "medium_quality",
                     eval_metric: str = "mean_absolute_error", model_dir=None,
                     log_fn=print):
    """Latih AutoGluon TabularPredictor HANYA pada train_feat (test set tidak disentuh).

    AutoGluon otomatis mencoba banyak model + stacking/ensembling, memilih kombinasi
    terbaik lewat validasi internal (holdout/bagged dari TRAIN saja) -- test set global
    dari pipeline sama sekali tidak dilihat AutoGluon selama fit().

    Return: (predictor, leaderboard_df)
    """
    # Import di dalam fungsi (bukan di top-level module) supaya import app.pipeline.runner
    # tidak langsung gagal kalau autogluon belum terpasang -- caller (runner.py) yang
    # menentukan apakah fitur ini dipakai (cfg["autogluon_enabled"]) dan membungkusnya
    # dengan try/except.
    from autogluon.tabular import TabularPredictor

    missing = [c for c in feature_cols + [target] if c not in train_feat.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di train_feat: {missing}")

    cols = feature_cols + [target]
    train_df = train_feat[cols].copy()

    log_fn(f"[AUTOGLUON] Mulai training: {len(train_df):,} baris x {len(feature_cols)} fitur "
           f"| time_limit={time_limit}s | presets={presets} | eval_metric={eval_metric}.")
    t0 = time.time()

    predictor = TabularPredictor(
        label=target,
        problem_type="regression",
        eval_metric=eval_metric,
        path=str(model_dir) if model_dir is not None else None,
        verbosity=1,
    )
    predictor.fit(
        train_data=train_df,
        time_limit=time_limit,
        presets=presets,
    )

    elapsed = time.time() - t0
    try:
        leaderboard = predictor.leaderboard(silent=True)
    except Exception:
        leaderboard = pd.DataFrame()

    log_fn(f"[AUTOGLUON] Training selesai dalam {elapsed:.1f} detik. "
           f"Model terbaik (validasi internal AutoGluon): {predictor.model_best}.")
    return predictor, leaderboard


def predict_autogluon(predictor, test_feat: pd.DataFrame, feature_cols: list, log_fn=print):
    """Prediksi AutoGluon pada test_feat. Hanya memakai kolom fitur (feature_cols),
    persis seperti mdl.predict_test() untuk XGBoost."""
    X_test = test_feat[feature_cols]
    pred = predictor.predict(X_test)
    pred = np.asarray(pred, dtype=float)
    log_fn(f"[AUTOGLUON] Prediksi selesai untuk {len(test_feat):,} baris test.")
    return pred
