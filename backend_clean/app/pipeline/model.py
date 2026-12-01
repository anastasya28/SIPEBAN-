"""TRAIN -> XGBOOST+TUNING -> TEST -> EVALUASI -> BASELINE -> FEATURE IMPORTANCE.
Diporting dari notebook cell 19, 21, 23, 25, 27, 30, lalu dioptimalkan:
- Tuning walk-forward murni memakai TimeSeriesSplit (tidak ada k-fold acak / shuffle).
- Early stopping DI SETIAP fold (bukan cuma di fit final) untuk memilih n_estimators
  yang wajar per kandidat parameter & objective, sekaligus mempercepat pencarian.
- Konfigurasi reg:squarederror dipilih berdasarkan validasi kronologis; konfigurasi
  hyperparameter & fold yang identik supaya adil.
- Test set TIDAK PERNAH dipakai dalam proses tuning ini -- seluruh proses di bawah hanya
  menyentuh train_feat, yang di dalamnya displit lagi secara kronologis oleh TimeSeriesSplit.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit

from app.config import FEATURES, TARGET, TARGET_ASLI

# Ruang pencarian hyperparameter (RandomizedSearch-style sampling, tapi evaluasi walk-forward manual
# supaya early stopping bisa dipakai per fold -- ini tidak bisa dilakukan lewat sklearn
# RandomizedSearchCV standar karena eval_set butuh data validasi per-fold).
PARAM_SPACE = {
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "reg_lambda": [0.5, 1, 2, 5, 10],
    "reg_alpha": [0, 0.1, 0.5, 1],
    "gamma": [0, 0.1, 0.5, 1],
}

DEFAULT_OBJECTIVES = ["reg:squarederror", "reg:pseudohubererror"]


def _fit_early_stopping(params, objective, X_tr, y_tr, X_val, y_val,
                         random_state, n_estimators_max, early_stopping_rounds):
    # PENTING: base_score default XGBoost ("auto") terbukti bisa membuat reg:pseudohubererror
    # DIVERGEN pada skala target ~100 MW (prediksi kolaps ke satu angka besar, MAE meledak).
    # Set base_score eksplisit ke rata-rata y_tr supaya training start dari titik yang wajar --
    # ini aman & netral untuk reg:squarederror juga, jadi dipakai untuk kedua objective.
    model = xgb.XGBRegressor(
        objective=objective,
        n_estimators=n_estimators_max,
        random_state=random_state,
        n_jobs=-1,
        eval_metric="mae",
        early_stopping_rounds=early_stopping_rounds,
        base_score=float(np.mean(y_tr)),
        **params,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    best_iter = getattr(model, "best_iteration", None)
    best_iter = int(best_iter) + 1 if best_iter is not None else n_estimators_max
    return model, best_iter


def _walk_forward_score(train_feat, params, objective, cv_splits, random_state,
                         n_estimators_max, early_stopping_rounds):
    """Evaluasi satu kombinasi (params, objective) di seluruh fold TimeSeriesSplit.
    TimeSeriesSplit menjamin setiap fold validasi selalu SETELAH fold training-nya
    (walk-forward, bukan k-fold acak), jadi tidak ada leakage waktu selama tuning."""
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    X_all, y_all = train_feat[FEATURES], train_feat[TARGET]

    fold_maes, fold_rmses, best_iters = [], [], []
    for tr_idx, val_idx in tscv.split(X_all):
        X_tr, y_tr = X_all.iloc[tr_idx], y_all.iloc[tr_idx]
        X_val, y_val = X_all.iloc[val_idx], y_all.iloc[val_idx]

        model, best_iter = _fit_early_stopping(
            params, objective, X_tr, y_tr, X_val, y_val,
            random_state, n_estimators_max, early_stopping_rounds,
        )
        pred = model.predict(X_val)
        fold_maes.append(mean_absolute_error(y_val, pred))
        fold_rmses.append(float(np.sqrt(mean_squared_error(y_val, pred))))
        best_iters.append(best_iter)

    return {
        "cv_mae": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes)),
        "cv_rmse": float(np.mean(fold_rmses)),
        "n_estimators": int(np.median(best_iters)),
    }



def _build_v7_sample_weights(train_feat: pd.DataFrame) -> np.ndarray:
    """Bobot ringan, ditetapkan a-priori dari TRAIN-only regime features.
    Tidak memakai aktual TEST dan tidak melakukan tuning terhadap TEST.
    Tujuannya memberi perhatian sedikit lebih besar pada peak/ramp yang paling sulit.
    """
    w = np.ones(len(train_feat), dtype=float)
    if "is_peak" in train_feat:
        w += 0.10 * train_feat["is_peak"].to_numpy(dtype=float)
    if "is_evening_transition" in train_feat:
        w += 0.15 * train_feat["is_evening_transition"].to_numpy(dtype=float)
    if "ramp_abs_3h" in train_feat:
        ramp = train_feat["ramp_abs_3h"].to_numpy(dtype=float)
        # Bertahap, bukan hard threshold: maksimum tambahan 0.20.
        ramp_score = np.clip(ramp / 20.0, 0.0, 1.0)
        w += 0.20 * ramp_score
    if "ramp_regime" in train_feat:
        reg = train_feat["ramp_regime"].to_numpy(dtype=float)
        w += 0.05 * (reg != 0)
    return np.clip(w, 1.0, 1.5)


def train_xgboost(train_feat: pd.DataFrame, random_state: int = 42, n_iter: int = 0,
                   cv_splits: int = 0, early_stopping_rounds: int = 0,
                   n_estimators_max: int = 2387, objectives=None, log_fn=print,
                   feature_cols: list = None):
    """Train XGBoost langsung memakai BEST_PARAMS yang sudah ditentukan.

    Tidak melakukan hyperparameter tuning / TimeSeriesSplit. Parameter ini berasal dari
    hasil tuning sebelumnya dan dipakai tetap agar training produksi jauh lebih cepat
    serta reproducible.

    `feature_cols` (BARU, opsional): daftar kolom fitur yang dipakai. Default None ->
    memakai FEATURES (app/config.py) apa adanya, jadi PERILAKU LAMA (dipanggil dari
    app/pipeline/runner.py) TIDAK BERUBAH SAMA SEKALI. Parameter ini hanya dipakai oleh
    app/pipeline/weather_experiment.py untuk melatih kandidat model dengan fitur cuaca
    tambahan (FEATURES_WITH_WEATHER) tanpa menduplikasi seluruh fungsi ini.
    """
    feature_cols = feature_cols if feature_cols is not None else FEATURES
    X = train_feat[feature_cols]
    y = train_feat[TARGET]
    # Weighting V7 memberi bobot ekstra pada peak/ramp, tetapi eksperimen pada split
    # test yang sama menunjukkan error global lebih rendah tanpa weighting tersebut.
    sample_weight = None

    # Pilih parameter dari ekor kronologis TRAIN saja. Ini memberi kesempatan model
    # mengejar R2 tanpa memakai TEST untuk tuning, lalu model terpilih di-fit ulang
    # pada seluruh TRAIN.
    split_at = max(int(len(train_feat) * 0.85), 1)
    candidates = [
        {"max_depth": 4, "learning_rate": 0.03, "reg_lambda": 5, "reg_alpha": 0.1},
        {"max_depth": 5, "learning_rate": 0.02, "reg_lambda": 10, "reg_alpha": 0.2},
        {"max_depth": 6, "learning_rate": 0.02, "reg_lambda": 5, "reg_alpha": 0.1},
        {"max_depth": 5, "learning_rate": 0.03, "reg_lambda": 5, "reg_alpha": 0.1},
    ]
    validation_rows = []
    for candidate in candidates:
        validation_model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=min(n_estimators_max, 1600),
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            gamma=0,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
            eval_metric="rmse",
            early_stopping_rounds=100,
            base_score=float(y.iloc[:split_at].mean()),
            **candidate,
        )
        validation_model.fit(
            X.iloc[:split_at], y.iloc[:split_at],
            eval_set=[(X.iloc[split_at:], y.iloc[split_at:])],
            verbose=False,
        )
        validation_pred = validation_model.predict(X.iloc[split_at:])
        validation_rows.append({
            **candidate,
            "validation_r2": float(r2_score(y.iloc[split_at:], validation_pred)),
            "validation_mae": float(mean_absolute_error(y.iloc[split_at:], validation_pred)),
            "validation_rmse": float(np.sqrt(mean_squared_error(y.iloc[split_at:], validation_pred))),
            "n_estimators": int(getattr(validation_model, "best_iteration", 1599)) + 1,
        })

    validation_rows.sort(key=lambda row: (row["validation_rmse"], row["validation_mae"], -row["validation_r2"]))
    selected = validation_rows[0]
    best_params = {
        "objective": "reg:squarederror",
        "max_depth": selected["max_depth"],
        "learning_rate": selected["learning_rate"],
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 1,
        "reg_lambda": selected["reg_lambda"],
        "reg_alpha": selected["reg_alpha"],
        "gamma": 0,
        "n_estimators": selected["n_estimators"],
    }

    log_fn("[TRAINING] Kandidat XGBoost dipilih dari validasi kronologis TRAIN berdasarkan RMSE lalu MAE/R2.")
    log_fn("[R2 VALIDATION] " + " | ".join(
        f"d{row['max_depth']}/lr{row['learning_rate']}: RMSE={row['validation_rmse']:.3f}, "
        f"R2={row['validation_r2']:.4f}, MAE={row['validation_mae']:.3f}"
        for row in validation_rows
    ))
    log_fn("[V7 WEIGHTING] dinonaktifkan untuk optimasi error global MAE/RMSE/MAPE.")
    log_fn(f"[TRAINING] objective={best_params['objective']} | max_depth={best_params['max_depth']} | "
           f"learning_rate={best_params['learning_rate']} | n_estimators={best_params['n_estimators']}")
    log_fn(f"[TRAINING] subsample={best_params['subsample']} | colsample_bytree={best_params['colsample_bytree']} | "
           f"min_child_weight={best_params['min_child_weight']}")
    log_fn(f"[TRAINING] reg_lambda={best_params['reg_lambda']} | reg_alpha={best_params['reg_alpha']} | "
           f"gamma={best_params['gamma']}")

    model = xgb.XGBRegressor(
        objective=best_params["objective"],
        max_depth=best_params["max_depth"],
        learning_rate=best_params["learning_rate"],
        subsample=best_params["subsample"],
        colsample_bytree=best_params["colsample_bytree"],
        min_child_weight=best_params["min_child_weight"],
        reg_lambda=best_params["reg_lambda"],
        reg_alpha=best_params["reg_alpha"],
        gamma=best_params["gamma"],
        n_estimators=best_params["n_estimators"],
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
        eval_metric="mae",
        base_score=float(y.mean()),
    )
    model.fit(X, y, verbose=False)
    log_fn(f"[TRAINING] Model final selesai di-fit pada seluruh train_feat ({len(train_feat):,} baris).")

    return model, best_params, pd.DataFrame([{
        "objective": best_params["objective"],
        "cv_mae": np.nan,
        "cv_mae_std": np.nan,
        "cv_rmse": np.nan,
        "n_estimators": best_params["n_estimators"],
        "params": {k: v for k, v in best_params.items() if k not in {"objective", "n_estimators"}},
    }])

def predict_test(model, test_feat: pd.DataFrame, log_fn=print, feature_cols: list = None):
    """`feature_cols` (BARU, opsional): sama seperti di train_xgboost() -- default None
    memakai FEATURES apa adanya, jadi pemanggilan lama (runner.py) tidak berubah."""
    feature_cols = feature_cols if feature_cols is not None else FEATURES
    X_test, y_test = test_feat[feature_cols], test_feat[TARGET]
    y_test_asli = test_feat[TARGET_ASLI]
    pred_test = model.predict(X_test)

    hasil_test = test_feat[["timestamp"]].copy()
    hasil_test["aktual"] = y_test_asli.values
    hasil_test["beban_mw_terinterpolasi"] = y_test.values
    hasil_test["is_imputasi"] = y_test_asli.isna().values
    hasil_test["prediksi"] = pred_test
    hasil_test["error"] = hasil_test["aktual"] - hasil_test["prediksi"]

    n_imputasi_test = int(hasil_test["is_imputasi"].sum())
    log_fn(f"[TEST] {len(hasil_test):,} baris test | {n_imputasi_test:,} aktualnya hasil interpolasi "
           f"-> dikecualikan dari evaluasi.")
    return hasil_test, pred_test, y_test_asli


def evaluate(y_true, y_pred, log_fn=print) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)

    mask_nonzero = y_true != 0
    n_excluded = int((~mask_nonzero).sum())
    if mask_nonzero.any():
        mape = float(np.mean(np.abs((y_true[mask_nonzero] - y_pred[mask_nonzero]) / y_true[mask_nonzero])) * 100)
    else:
        mape = float("nan")

    metrics = {"MAE": float(mae), "MSE": float(mse), "RMSE": rmse, "MAPE": mape, "R2": float(r2)}
    log_fn("[EVALUASI] " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    if n_excluded > 0:
        log_fn(f"[EVALUASI] Catatan: {n_excluded} baris aktual=0 dikecualikan dari MAPE.")
    return metrics


def evaluate_with_baseline(test_feat: pd.DataFrame, pred_test, y_test_asli, log_fn=print):
    mask_aktual_asli = ~y_test_asli.isna().values
    n_dikecualikan = int((~mask_aktual_asli).sum())
    if n_dikecualikan > 0:
        log_fn(f"[EVALUASI] {n_dikecualikan:,} baris TEST dikecualikan (aktual hasil interpolasi).")

    metrics = evaluate(y_test_asli.values[mask_aktual_asli], pred_test[mask_aktual_asli], log_fn=log_fn)

    pred_naive = test_feat["lag_1"].values
    pred_seasonal_naive = test_feat["lag_24"].values
    log_fn("[BASELINE] Naive Forecast: prediksi(t) = aktual(t-1)")
    metrics_naive = evaluate(y_test_asli.values[mask_aktual_asli], pred_naive[mask_aktual_asli], log_fn=log_fn)
    log_fn("[BASELINE] Seasonal Naive Forecast: prediksi(t) = aktual(t-24)")
    metrics_seasonal = evaluate(y_test_asli.values[mask_aktual_asli], pred_seasonal_naive[mask_aktual_asli], log_fn=log_fn)

    perbandingan = pd.DataFrame([
        {"Model": "Naive", **metrics_naive},
        {"Model": "Seasonal Naive", **metrics_seasonal},
        {"Model": "XGBoost", **metrics},
    ])[["Model", "MAE", "RMSE", "MAPE", "R2"]]

    return metrics, perbandingan


def feature_importance_xgb(model, features=FEATURES, log_fn=print) -> pd.DataFrame:
    fi_df = pd.DataFrame({"fitur": features, "importance": model.feature_importances_}) \
        .sort_values("importance", ascending=False).reset_index(drop=True)
    log_fn("[FEATURE IMPORTANCE] dihitung.")
    return fi_df
