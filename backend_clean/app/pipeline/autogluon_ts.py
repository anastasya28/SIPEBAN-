"""AUTOGLUON TIMESERIES -- 7 MODEL DEEP LEARNING UNTUK FORECAST BEBAN.

Modul ini menggantikan forecast rekursif XGBoost + LSTM dengan 7 model deep learning dari
`autogluon.timeseries` (backend GluonTS / PyTorch):

    DeepAR, DLinear, PatchTST, SimpleFeedForward, TemporalFusionTransformer, TiDE, WaveNet

Alur:
1. BACKTEST   : fit pada data sebelum test set, prediksi `test_size_days` hari ke depan,
                bandingkan dengan aktual -> tabel metrik (MAE/RMSE/MAPE/R2) per model.
2. FORECAST   : fit ulang pada seluruh histori (< forecast_year), prediksi seluruh tahun
                forecast_year per jam -> tabel prediksi 7 model (satu kolom per model).

Semua import `autogluon.timeseries` dilakukan di dalam fungsi supaya `import app.pipeline.runner`
tidak gagal kalau library belum terpasang.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import TARGET

# Urutan & nama kunci model sesuai yang dikenali AutoGluon TimeSeries.
DL_MODELS = [
    "DeepAR",
    "DLinear",
    "PatchTST",
    "SimpleFeedForward",
    "TemporalFusionTransformer",
    "TiDE",
    "WaveNet",
]

# Nama kolom yang rapi untuk tabel/CSV/API.
MODEL_COLUMN = {
    "DeepAR": "deepar",
    "DLinear": "dlinear",
    "PatchTST": "patchtst",
    "SimpleFeedForward": "simplefeedforward",
    "TemporalFusionTransformer": "tft",
    "TiDE": "tide",
    "WaveNet": "wavenet",
}
MODEL_LABEL = {
    "DeepAR": "DeepAR",
    "DLinear": "DLinear",
    "PatchTST": "PatchTST",
    "SimpleFeedForward": "SimpleFeedForward",
    "TemporalFusionTransformer": "Temporal Fusion Transformer",
    "TiDE": "TiDE",
    "WaveNet": "WaveNet",
}

ITEM_ID = "beban_riau"


def _hyperparameters(context_length: int, max_epochs: int, batch_size: int) -> dict:
    """Hyperparameter ringan per model (supaya training 7 model muat di waktu wajar).

    `context_length` = panjang histori (jam) yang dilihat model; `max_epochs` memakai
    `max_epochs` GluonTS lewat kunci `max_epochs`.
    """
    common = {"context_length": context_length, "max_epochs": max_epochs, "batch_size": batch_size}
    return {
        "DeepAR": dict(common),
        "DLinear": dict(common),
        "PatchTST": dict(common),
        "SimpleFeedForward": dict(common),
        "TemporalFusionTransformer": dict(common),
        "TiDE": dict(common),
        "WaveNet": dict(common),
    }


def to_timeseries_df(history: pd.DataFrame, target: str = TARGET):
    """DataFrame [timestamp, beban_mw] -> TimeSeriesDataFrame per jam, tanpa lubang."""
    from autogluon.timeseries import TimeSeriesDataFrame

    s = (
        history[["timestamp", target]]
        .dropna()
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .set_index("timestamp")[target]
        .asfreq("h")
        .interpolate(method="time", limit_direction="both")
    )
    df = s.reset_index()
    df.columns = ["timestamp", "target"]
    df["item_id"] = ITEM_ID
    return TimeSeriesDataFrame.from_data_frame(df, id_column="item_id", timestamp_column="timestamp")


def _fit_predictor(train_ts, prediction_length: int, model_dir, time_limit: int, hyper: dict,
                   models: list, log_fn=print):
    from autogluon.timeseries import TimeSeriesPredictor

    predictor = TimeSeriesPredictor(
        prediction_length=prediction_length,
        target="target",
        eval_metric="MAE",
        freq="h",
        path=str(model_dir),
        verbosity=1,
    )
    t0 = time.time()
    predictor.fit(
        train_data=train_ts,
        hyperparameters={m: hyper[m] for m in models},
        time_limit=time_limit,
        enable_ensemble=False,   # kita mau melihat 7 model apa adanya, bukan ensemble
        skip_model_selection=False,
    )
    log_fn(f"[AG-TS] Fit selesai dalam {time.time() - t0:.1f} detik.")
    return predictor


def _predict_all_models(predictor, train_ts, models: list, log_fn=print) -> pd.DataFrame:
    """Prediksi mean tiap model -> DataFrame wide [timestamp, <kolom model>...].

    Model yang gagal predict di-skip (kolom NaN), bukan menggagalkan seluruh tabel.
    """
    out = None
    for m in models:
        try:
            pred = predictor.predict(train_ts, model=m)
            ser = pred["mean"].reset_index(level=0, drop=True).rename(MODEL_COLUMN[m])
            out = ser.to_frame() if out is None else out.join(ser, how="outer")
            log_fn(f"[AG-TS] Prediksi {MODEL_LABEL[m]} OK ({len(ser):,} titik).")
        except Exception as e:  # noqa: BLE001
            log_fn(f"[AG-TS] Prediksi {MODEL_LABEL[m]} GAGAL: {type(e).__name__}: {e}")
    if out is None:
        raise RuntimeError("Semua model deep learning gagal menghasilkan prediksi.")
    out.index.name = "timestamp"
    return out.reset_index()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[m], y_pred[m]
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
    err = y_true - y_pred
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err / np.where(y_true == 0, np.nan, y_true))) * 100),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }


def run_backtest(full_history: pd.DataFrame, test_size_days: int, out_dir: Path, cfg: dict,
                 models: list = None, log_fn=print):
    """Fit di data sebelum `test_size_days` terakhir, prediksi periode itu, hitung metrik.

    Return: (tabel_prediksi_wide, tabel_metrik)
      tabel_prediksi_wide : [timestamp, aktual, deepar, dlinear, ...]
      tabel_metrik        : [Model, MAE, RMSE, MAPE, R2]  (diurutkan MAE naik)
    """
    models = models or DL_MODELS
    horizon = int(test_size_days) * 24
    ts_all = to_timeseries_df(full_history)
    n = len(ts_all)
    if n <= horizon + 24 * 30:
        raise ValueError("Histori terlalu pendek untuk backtest deep learning.")

    train_ts = ts_all.slice_by_timestep(None, -horizon)
    test_ts = ts_all.slice_by_timestep(-horizon, None)
    log_fn(f"[AG-TS] Backtest: train={len(train_ts):,} jam, test={len(test_ts):,} jam, "
           f"{len(models)} model.")

    hyper = _hyperparameters(cfg.get("ag_ts_context_length", 336),
                             cfg.get("ag_ts_max_epochs", 20),
                             cfg.get("ag_ts_batch_size", 64))
    predictor = _fit_predictor(
        train_ts, prediction_length=horizon, model_dir=out_dir / "autogluon_ts_backtest",
        time_limit=cfg.get("ag_ts_time_limit_backtest", 1800), hyper=hyper, models=models,
        log_fn=log_fn,
    )
    wide = _predict_all_models(predictor, train_ts, models, log_fn=log_fn)

    actual = test_ts["target"].reset_index(level=0, drop=True).rename("aktual").reset_index()
    actual.columns = ["timestamp", "aktual"]
    wide = actual.merge(wide, on="timestamp", how="left")

    rows = []
    for m in models:
        col = MODEL_COLUMN[m]
        if col in wide.columns:
            rows.append({"Model": MODEL_LABEL[m], **_metrics(wide["aktual"], wide[col])})
    metrics = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    log_fn("[AG-TS] Metrik backtest:\n" + metrics.to_string(index=False))
    return wide, metrics


def run_forecast(full_history: pd.DataFrame, forecast_year: int, out_dir: Path, cfg: dict,
                 models: list = None, log_fn=print) -> pd.DataFrame:
    """Fit di seluruh histori (< forecast_year), prediksi 1 Jan - 31 Des forecast_year per jam.

    Return: DataFrame wide [timestamp, deepar, dlinear, patchtst, simplefeedforward, tft,
    tide, wavenet]. Kolom 'prediksi_beban_mw' (rata-rata model yang berhasil) ditambahkan
    sebagai ringkasan supaya agregasi daily/monthly/yearly lama tetap bisa dipakai.
    """
    models = models or DL_MODELS
    hist = full_history[full_history["timestamp"] < pd.Timestamp(f"{forecast_year}-01-01")]
    ts_hist = to_timeseries_df(hist)
    last_ts = ts_hist.index.get_level_values("timestamp").max()
    target_start = pd.Timestamp(f"{forecast_year}-01-01 00:00")
    target_end = pd.Timestamp(f"{forecast_year}-12-31 23:00")
    # Jarak dari akhir histori ke akhir tahun target = panjang prediksi (jam).
    horizon = int((target_end - last_ts) / pd.Timedelta(hours=1))
    if horizon <= 0:
        raise ValueError("Histori sudah melewati akhir tahun forecast.")
    log_fn(f"[AG-TS] Forecast {forecast_year}: histori sampai {last_ts}, horizon {horizon:,} jam.")

    hyper = _hyperparameters(cfg.get("ag_ts_context_length", 336),
                             cfg.get("ag_ts_max_epochs", 20),
                             cfg.get("ag_ts_batch_size", 64))
    predictor = _fit_predictor(
        ts_hist, prediction_length=horizon, model_dir=out_dir / "autogluon_ts_forecast",
        time_limit=cfg.get("ag_ts_time_limit_forecast", 3600), hyper=hyper, models=models,
        log_fn=log_fn,
    )
    wide = _predict_all_models(predictor, ts_hist, models, log_fn=log_fn)
    wide = wide[(wide["timestamp"] >= target_start) & (wide["timestamp"] <= target_end)]
    wide = wide.sort_values("timestamp").reset_index(drop=True)

    model_cols = [MODEL_COLUMN[m] for m in models if MODEL_COLUMN[m] in wide.columns]
    wide["prediksi_beban_mw"] = wide[model_cols].mean(axis=1)
    return wide
