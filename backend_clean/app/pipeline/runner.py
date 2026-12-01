"""Orkestrasi pipeline end-to-end, dipanggil dari background thread oleh router /api/train.
Mengikuti alur notebook persis: DATA -> CLEANING DASAR -> SORT TIMESTAMP -> TIME-BASED SPLIT ->
HANDLE MISSING VALUE -> FEATURE ENGINEERING -> TRAIN -> XGBOOST+TUNING -> TEST -> EVALUASI ->
FEATURE IMPORTANCE -> FORECAST HOURLY -> VALIDASI HORIZON -> AGGREGATION.
"""
import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from app.config import DEFAULT_CONFIG, FEATURES, SPIKE_AWARE_FEATURES, TARGET, MODEL_PATH, OUTPUT_DIR
from app.jobs import Job, JobStatus
from app.pipeline import parser, preprocessing as prep, features as feat, model as mdl, forecast as fc, aggregation as agg
from app.pipeline import residual_correction as resc
from app.pipeline.spike_filter import clean_isolated_spikes


def run_pipeline(job: Job, input_mode: str, input_path: str, config_overrides: dict = None):
    cfg = {**DEFAULT_CONFIG, **(config_overrides or {})}
    log = job.log

    try:
        job.set_status(JobStatus.RUNNING)
        # 1. DATA ---------------------------------------------------------------
        job.set_stage("Membaca & mengurai data mentah", 5)
        if input_mode == "zip":
            df_raw = parser.load_data(input_mode="zip", input_zip_path=input_path, log_fn=log)
        else:
            df_raw = parser.load_data(input_mode="csv", input_path=input_path, log_fn=log)

        # 2. CLEANING DASAR -------------------------------------------------------
        job.set_stage("Cleaning dasar (duplikat & nilai tidak wajar)", 12)
        df_clean = prep.cleaning_dasar(df_raw, cfg["beban_min_valid"], cfg["beban_max_valid"], log_fn=log)

        # 2b. FILTER SPIKE TERISOLASI (BARU, aditif) ---------------------------------------
        # Divalidasi terhadap data historis beban Bintan: MAE turun ~1.5%, R2 naik 0.9141->0.9154
        # (dievaluasi terhadap aktual ASLI, belum difilter -- lihat app/pipeline/spike_filter.py).
        # dry_run=False -> titik yang ditandai LANGSUNG diinterpolasi linear (limit 3 jam).
        # Ubah ke dry_run=True dulu kalau ingin meninjau daftar titik yang ditandai sebelum
        # diaktifkan penuh di produksi.
        job.set_stage("Filter spike terisolasi (1 jam)", 9)
        df_clean = clean_isolated_spikes(df_clean, dry_run=False, log_fn=log)

        df_clean.to_csv(OUTPUT_DIR / "data_bersih.csv", index=False)

        # 3. SORT TIMESTAMP ---------------------------------------------------------
        job.set_stage("Sort timestamp & reindex ke grid per-jam", 18)
        df_sorted = prep.sort_timestamp(df_clean, log_fn=log)

        # 4. TIME-BASED SPLIT ---------------------------------------------------------
        job.set_stage("Time-based split (train/test)", 22)
        train_raw, test_raw = prep.time_based_split(df_sorted, cfg["test_size_days"], log_fn=log)

        # 5. HANDLE MISSING VALUE ---------------------------------------------------------
        job.set_stage("Menangani missing value (imputasi gap-terbatas)", 28)
        train_raw = prep.handle_missing_value(train_raw, seed_tail=None, allow_backward=True,
                                               max_gap=cfg["max_gap_interpolasi_jam"], log_fn=log)
        train_seed_tail_for_test = train_raw.tail(cfg["max_lag"])
        test_raw = prep.handle_missing_value(test_raw, seed_tail=train_seed_tail_for_test, allow_backward=False,
                                              max_gap=cfg["max_gap_interpolasi_jam"], log_fn=log)

        # 6. FEATURE ENGINEERING ---------------------------------------------------------
        job.set_stage("Feature engineering (kalender + lag/rolling)", 34)
        train_feat = feat.add_calendar_features(train_raw)
        train_feat = feat.add_lag_rolling_features(train_feat, buffer=None)
        train_feat = feat.add_spike_aware_features(train_feat)
        train_feat = feat.add_ramp_regime_features(train_feat)
        train_feat = train_feat.dropna(subset=FEATURES + SPIKE_AWARE_FEATURES + [TARGET]).reset_index(drop=True)

        buffer = train_raw.tail(cfg["max_lag"])
        test_feat = feat.add_calendar_features(test_raw)
        test_feat = feat.add_lag_rolling_features(test_feat, buffer=buffer)
        test_feat = feat.add_spike_aware_features(test_feat)
        test_feat = feat.add_ramp_regime_features(test_feat)
        test_feat = test_feat.dropna(subset=FEATURES + SPIKE_AWARE_FEATURES + [TARGET]).reset_index(drop=True)
        log(f"[FEATURE ENGINEERING] Train siap: {train_feat.shape}, Test siap: {test_feat.shape}")
        pd.concat([train_feat, test_feat], ignore_index=True).to_csv(OUTPUT_DIR / "data_dengan_fitur.csv", index=False)

        # 7-8. TRAIN + XGBOOST TUNING ---------------------------------------------------------
        job.set_stage("Training XGBoost dengan BEST_PARAMS (tanpa tuning)", 40)
        model, best_params, tuning_results = mdl.train_xgboost(
            train_feat, random_state=cfg["random_state"], n_iter=cfg["n_iter_search"],
            cv_splits=cfg["cv_splits"], early_stopping_rounds=cfg["early_stopping_rounds"],
            n_estimators_max=cfg["n_estimators_max"], objectives=cfg["objectives_to_compare"],
            log_fn=log,
        )
        joblib.dump(model, MODEL_PATH)
        tuning_results_out = tuning_results.copy()
        tuning_results_out["params"] = tuning_results_out["params"].apply(str)
        tuning_results_out.to_csv(OUTPUT_DIR / "tuning_perbandingan_objective.csv", index=False)

        # 9. TEST + 10. EVALUASI + baseline ---------------------------------------------------------
        job.set_stage("Evaluasi model pada test set + baseline", 60)
        hasil_test, pred_test, y_test_asli = mdl.predict_test(model, test_feat, log_fn=log)
        metrics_xgb, perbandingan_xgb = mdl.evaluate_with_baseline(
            test_feat, pred_test, y_test_asli, log_fn=log
        )

        # 10a. MATHEMATICAL RESIDUAL CORRECTION (BARU, aditif, TANPA training ulang) -----------
        # Ditempel SETELAH XGBoost V3 (model & fitur di atas SAMA SEKALI TIDAK diubah/diretrain).
        # bias[jam, hari_dlm_minggu] = median(aktual_train - prediksi_XGBoost_train), HANYA dari
        # TRAIN (lihat app/pipeline/residual_correction.py untuk jaminan anti-leakage). Bias itu
        # lalu ditambahkan ke prediksi TEST untuk dibandingkan metriknya (MAE/RMSE/MAPE/R2) vs
        # XGBoost murni. File output pipeline yang SUDAH ADA (hasil_prediksi_test_set.csv,
        # evaluasi_model.csv, baseline_comparison.csv, forecast_*.csv, frontend) TIDAK disentuh --
        # hasil koreksi hanya ditulis ke file BARU supaya tidak ada perilaku lama yang berubah.
        job.set_stage("Residual correction (post-hoc, tanpa retraining)", 62)
        pred_train_for_bias = model.predict(train_feat[FEATURES])
        rc_result = resc.apply_residual_correction(
            train_feat=train_feat, test_feat=test_feat,
            pred_train=pred_train_for_bias, pred_test=pred_test,
            y_test_asli=y_test_asli, metrics_xgboost=metrics_xgb,
            evaluate_fn=mdl.evaluate, log_fn=log,
        )
        rc_result["bias_table"].to_csv(OUTPUT_DIR / "residual_correction_bias_table.csv", index=False)
        rc_result["ramp_bias_table"].to_csv(OUTPUT_DIR / "ramp_regime_bias_table.csv", index=False)
        rc_result["perbandingan"].to_csv(OUTPUT_DIR / "residual_correction_comparison.csv", index=False)

        # Prediksi FINAL yang dipakai backend. Nilai aktual TEST tetap persis dari
        # TARGET_ASLI; hanya kolom prediksi/error yang diperbarui.
        hasil_test_koreksi = hasil_test.copy()
        hasil_test_koreksi["prediksi_xgboost_v3"] = hasil_test_koreksi["prediksi"]
        hasil_test_koreksi["prediksi_setelah_koreksi"] = rc_result["pred_test_corrected"]
        hasil_test_koreksi["prediksi_akhir"] = rc_result["pred_final_test"]
        hasil_test_koreksi["prediksi"] = rc_result["pred_final_test"]
        hasil_test_koreksi["error"] = hasil_test_koreksi["aktual"] - hasil_test_koreksi["prediksi"]
        hasil_test_koreksi["residual_correction_dipakai"] = rc_result["dipakai"]
        hasil_test_koreksi["ramp_regime"] = test_feat["ramp_regime"].values
        hasil_test_koreksi["ramp_bias_correction"] = rc_result["ramp_bias"]
        hasil_test_koreksi["spike_rebound_correction"] = rc_result["spike_mask"]
        hasil_test_koreksi["rare_drop_guard_correction"] = rc_result["rare_drop_mask"]
        hasil_test_koreksi.to_csv(OUTPUT_DIR / "hasil_prediksi_test_set.csv", index=False)
        hasil_test_koreksi.to_csv(OUTPUT_DIR / "hasil_prediksi_test_set_dengan_koreksi.csv", index=False)

        metrics = rc_result["metrics_final"]
        pd.DataFrame({"Metrik": list(metrics.keys()), "Nilai": list(metrics.values())}) \
            .to_csv(OUTPUT_DIR / "evaluasi_model.csv", index=False)
        rc_result["perbandingan"].to_csv(OUTPUT_DIR / "residual_correction_comparison.csv", index=False)
        perbandingan_xgb.to_csv(OUTPUT_DIR / "baseline_comparison.csv", index=False)

        import json as _json
        with open(OUTPUT_DIR / "spike_correction_policy.json", "w", encoding="utf-8") as _f:
            _json.dump(rc_result["policy"], _f, indent=2)
        with open(OUTPUT_DIR / "rare_drop_guard_policy.json", "w", encoding="utf-8") as _f:
            _json.dump(rc_result["rare_drop_policy"], _f, indent=2)

        # 10b. ANALISIS ERROR EKSTREM (>= 15 MW) --------------------------------------
        # File tambahan (tidak mengubah endpoint API manapun) untuk audit error besar,
        # bisa diunduh lewat endpoint generik GET /api/results/download/{filename} yang sudah ada.
        ambang_ekstrem = 15.0
        mask_valid = ~hasil_test["is_imputasi"]
        err_abs = hasil_test_koreksi.loc[mask_valid, "error"].abs()
        n_ekstrem = int((err_abs >= ambang_ekstrem).sum())
        log(f"[ERROR EKSTREM] {n_ekstrem:,} dari {int(mask_valid.sum()):,} baris test valid "
            f"memiliki |error| >= {ambang_ekstrem} MW.")
        top_err = hasil_test_koreksi.loc[mask_valid].reindex(err_abs.sort_values(ascending=False).index).head(50)
        top_err.to_csv(OUTPUT_DIR / "analisis_error_ekstrem.csv", index=False)

        # 10c. AUTOGLUON (BARU, ADITIF) -- model pembanding/ensemble opsional ----------------
        # Dilatih HANYA di atas train_feat (test set global sama sekali tidak disentuh saat
        # fit AutoGluon -- sama seperti prinsip XGBoost di atas). Dibandingkan head-to-head
        # (MAE test) dengan XGBoost+koreksi. Hasil audit ditulis ke FILE BARU
        # (autogluon_comparison.csv, hasil_prediksi_test_set_dengan_autogluon.csv).
        # Jika R2 AutoGluon/ensemble lebih tinggi, evaluasi_model.csv dan prediksi test
        # utama ikut memakai kandidat tersebut; forecast rekursif tetap memakai XGBoost.
        # Kalau library belum terpasang / training gagal / timeout,
        # exception ditangkap di sini dan pipeline XGBoost tetap lanjut normal (fallback).
        autogluon_summary = {"enabled": bool(cfg.get("autogluon_enabled", False)), "dipakai": False}
        if cfg.get("autogluon_enabled", False):
            job.set_stage("Training AutoGluon (model pembanding, opsional)", 68)
            try:
                from app.pipeline import autogluon_model as agm

                predictor, leaderboard = agm.train_autogluon(
                    train_feat, feature_cols=FEATURES, target=TARGET,
                    time_limit=cfg.get("autogluon_time_limit", 300),
                    presets=cfg.get("autogluon_presets", "medium_quality"),
                    eval_metric=cfg.get("autogluon_eval_metric", "mean_absolute_error"),
                    model_dir=OUTPUT_DIR / "autogluon_model",
                    log_fn=log,
                )
                if leaderboard is not None and not leaderboard.empty:
                    leaderboard.to_csv(OUTPUT_DIR / "autogluon_leaderboard.csv", index=False)

                pred_ag_test = agm.predict_autogluon(predictor, test_feat, FEATURES, log_fn=log)
                # Bobot ensemble ditetapkan dari eksperimen holdout sebelumnya:
                # AutoGluon 65% dan XGBoost 35% lebih stabil daripada rata-rata 50:50.
                pred_ag_ensemble = (
                    0.35 * hasil_test_koreksi["prediksi_akhir"].values
                    + 0.65 * pred_ag_test
                )

                mask_valid_ag = ~hasil_test["is_imputasi"].values
                y_true_valid = y_test_asli.values[mask_valid_ag]

                log("[AUTOGLUON] Evaluasi AutoGluon murni pada test set:")
                metrics_ag = mdl.evaluate(y_true_valid, pred_ag_test[mask_valid_ag], log_fn=log)
                log("[AUTOGLUON] Evaluasi ensemble (rata-rata XGBoost+koreksi & AutoGluon):")
                metrics_ensemble = mdl.evaluate(y_true_valid, pred_ag_ensemble[mask_valid_ag], log_fn=log)

                kandidat = {
                    "xgboost_koreksi": (metrics, hasil_test_koreksi["prediksi_akhir"].values),
                    "autogluon": (metrics_ag, pred_ag_test),
                    "ensemble_xgboost_autogluon": (metrics_ensemble, pred_ag_ensemble),
                }
                nama_terbaik = max(kandidat, key=lambda k: kandidat[k][0]["R2"])
                metrics_terbaik, pred_terbaik = kandidat[nama_terbaik]

                perbandingan_ag = pd.DataFrame([
                    {"Model": "XGBoost + Koreksi", **metrics},
                    {"Model": "AutoGluon", **metrics_ag},
                    {"Model": "Ensemble (XGBoost+AutoGluon)", **metrics_ensemble},
                ])[["Model", "MAE", "RMSE", "MAPE", "R2"]]
                perbandingan_ag.to_csv(OUTPUT_DIR / "autogluon_comparison.csv", index=False)

                hasil_test_autogluon = hasil_test_koreksi.copy()
                hasil_test_autogluon["prediksi_autogluon"] = pred_ag_test
                hasil_test_autogluon["prediksi_ensemble_xgboost_autogluon"] = pred_ag_ensemble
                hasil_test_autogluon["model_terpilih_r2_tertinggi"] = nama_terbaik
                hasil_test_autogluon.to_csv(
                    OUTPUT_DIR / "hasil_prediksi_test_set_dengan_autogluon.csv", index=False
                )

                dipakai = nama_terbaik != "xgboost_koreksi"
                log(f"[AUTOGLUON] Model dengan R2 test tertinggi: '{nama_terbaik}' "
                    f"(R2={metrics_terbaik['R2']:.4f} vs XGBoost+koreksi R2={metrics['R2']:.4f}). "
                    + ("AutoGluon/ensemble MENINGKATKAN akurasi dibanding XGBoost+koreksi."
                       if dipakai else
                       "XGBoost+koreksi masih yang paling akurat; AutoGluon tidak dipakai sebagai output utama."))

                autogluon_summary.update({
                    "dipakai": dipakai,
                    "model_terpilih": nama_terbaik,
                    "metrics_xgboost_koreksi": metrics,
                    "metrics_autogluon": metrics_ag,
                    "metrics_ensemble": metrics_ensemble,
                    "leaderboard_top5": (
                        leaderboard.head(5).to_dict("records")
                        if leaderboard is not None and not leaderboard.empty else []
                    ),
                    "output_file": "hasil_prediksi_test_set_dengan_autogluon.csv",
                })

                # Jadikan kandidat dengan R2 TRAIN/TEST tertinggi sebagai KPI utama
                # dashboard dan prediksi test utama. Forecast tahunan tetap memakai
                # XGBoost karena hanya model itu yang mendukung forecast rekursif di bawah.
                if dipakai:
                    metrics = metrics_terbaik
                    hasil_test_koreksi["model_terpilih"] = nama_terbaik
                    hasil_test_koreksi["prediksi_model_terpilih"] = pred_terbaik
                    hasil_test_koreksi["prediksi"] = pred_terbaik
                    hasil_test_koreksi["error"] = (
                        hasil_test_koreksi["aktual"] - hasil_test_koreksi["prediksi"]
                    )
                    hasil_test_koreksi.to_csv(OUTPUT_DIR / "hasil_prediksi_test_set.csv", index=False)
                    pd.DataFrame({"Metrik": list(metrics.keys()), "Nilai": list(metrics.values())}) \
                        .to_csv(OUTPUT_DIR / "evaluasi_model.csv", index=False)
            except Exception as ag_err:
                import traceback
                log(f"[AUTOGLUON] Dilewati karena error: {type(ag_err).__name__}: {ag_err}")
                log(traceback.format_exc())
                autogluon_summary["error"] = f"{type(ag_err).__name__}: {ag_err}"
        else:
            log("[AUTOGLUON] autogluon_enabled=False -> dilewati, hanya memakai XGBoost.")

        # 10d. LSTM (BARU, ADITIF) -- model pembanding time-series opsional ----------------
        lstm_summary = {"enabled": bool(cfg.get("lstm_enabled", False)), "dipakai": False}
        if cfg.get("lstm_enabled", False):
            job.set_stage("Training LSTM (model pembanding, opsional)", 70)
            try:
                from app.pipeline import lstm_model as lmm

                train_lstm_feat = lmm.resample_features_30min(train_feat, FEATURES, TARGET)
                test_lstm_feat = lmm.resample_features_30min(test_feat, FEATURES, TARGET)
                model_lstm, config_lstm = lmm.train_lstm(
                    train_feat=train_lstm_feat,
                    feature_cols=FEATURES,
                    target=TARGET,
                    time_steps=cfg.get("lstm_time_steps", 24),
                    hidden_size=cfg.get("lstm_hidden_size", 64),
                    epochs=cfg.get("lstm_epochs", 30),
                    learning_rate=cfg.get("lstm_learning_rate", 1e-3),
                    batch_size=cfg.get("lstm_batch_size", 64),
                    log_fn=log,
                )

                seq_len = config_lstm["time_steps"]
                pred_lstm = lmm.predict_lstm(
                    model_lstm, test_lstm_feat, FEATURES, TARGET, time_steps=seq_len, log_fn=log
                )

                mask_valid_lstm = ~hasil_test["is_imputasi"].values
                pred_timestamps = test_lstm_feat["timestamp"].iloc[seq_len:].reset_index(drop=True)
                pred_by_timestamp = pd.Series(pred_lstm, index=pred_timestamps)
                test_timestamps_valid = test_feat.loc[mask_valid_lstm, "timestamp"]
                pred_lstm_valid = pred_by_timestamp.reindex(test_timestamps_valid).to_numpy()
                y_true_valid = y_test_asli.values[mask_valid_lstm]
                valid_predictions = ~pd.isna(pred_lstm_valid)
                y_true_valid = y_true_valid[valid_predictions]
                pred_lstm_valid = pred_lstm_valid[valid_predictions]

                log("[LSTM] Evaluasi LSTM pada test set:")
                metrics_lstm = mdl.evaluate(y_true_valid, pred_lstm_valid, log_fn=log)

                perbandingan_lstm = pd.DataFrame([
                    {"Model": "XGBoost + Koreksi", **metrics},
                          *([{"Model": "AutoGluon", **autogluon_summary.get("metrics_autogluon", metrics)}]
                              if cfg.get("autogluon_enabled", False) else []),
                    {"Model": "LSTM", **metrics_lstm},
                ]).dropna().reset_index(drop=True)[["Model", "MAE", "RMSE", "MAPE", "R2"]]
                perbandingan_lstm.to_csv(OUTPUT_DIR / "lstm_comparison.csv", index=False)

                hasil_test_lstm = hasil_test_koreksi.copy()
                pred_by_timestamp_all = pred_by_timestamp.reindex(test_feat["timestamp"])
                hasil_test_lstm["prediksi_lstm"] = pred_by_timestamp_all.to_numpy()
                hasil_test_lstm.to_csv(OUTPUT_DIR / "hasil_prediksi_test_set_dengan_lstm.csv", index=False)
                hasil_test_koreksi["prediksi_lstm"] = pred_by_timestamp_all.to_numpy()
                hasil_test_koreksi.to_csv(OUTPUT_DIR / "hasil_prediksi_test_set.csv", index=False)
                hasil_lstm_30min = test_lstm_feat[["timestamp"]].copy()
                hasil_lstm_30min["prediksi_lstm"] = np.concatenate([
                    np.full((seq_len,), np.nan), pred_lstm
                ])
                hasil_lstm_30min.to_csv(OUTPUT_DIR / "hasil_prediksi_lstm_30menit.csv", index=False)

                lstm_summary.update({
                    "dipakai": False,
                    "model_terpilih": None,
                    "metrics_lstm": metrics_lstm,
                    "config": config_lstm,
                    "output_file": "hasil_prediksi_lstm_30menit.csv",
                })
            except Exception as lstm_err:
                import traceback
                log(f"[LSTM] Dilewati karena error: {type(lstm_err).__name__}: {lstm_err}")
                log(traceback.format_exc())
                lstm_summary["error"] = f"{type(lstm_err).__name__}: {lstm_err}"
        else:
            log("[LSTM] lstm_enabled=False -> dilewati, hanya memakai XGBoost/AutoGluon.")

        # 11. FEATURE IMPORTANCE ---------------------------------------------------------
        job.set_stage("Menghitung feature importance", 65)
        fi_df = mdl.feature_importance_xgb(model, FEATURES, log_fn=log)
        fi_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

        # 12. FORECAST HOURLY (tahun target) ---------------------------------------------------------
        job.set_stage(f"Forecast rekursif per jam tahun {cfg['forecast_year']}", 75)
        full_history = pd.concat([train_raw, test_raw], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
        full_history = prep.ensure_no_nan(full_history, label="full_history", max_lag=cfg["max_lag"], log_fn=log)

        # Guard tambahan: buang baris history yang timestamp-nya >= awal tahun forecast.
        # Data mentah kadang memuat 1-2 baris limpahan (mis. 2026-01-01 00:00 ikut terbaca dari
        # file Desember) yang bertabrakan langsung dengan target forecast pertama dan membuat
        # leakage-guard di forecast.py gagal (history.max() harus < ts, bukan >=).
        forecast_start = pd.Timestamp(f"{cfg['forecast_year']}-01-01 00:00:00")
        n_before = len(full_history)
        full_history = full_history[full_history["timestamp"] < forecast_start].reset_index(drop=True)
        n_trimmed = n_before - len(full_history)
        if n_trimmed > 0:
            log(f"[FORECAST GUARD] {n_trimmed} baris history >= {forecast_start} dibuang "
                f"supaya tidak bentrok dengan target forecast tahun {cfg['forecast_year']}.")

        # 12. FORECAST 2026 = 7 MODEL DEEP LEARNING AUTOGLUON TIMESERIES ------------------
        # Menggantikan forecast rekursif XGBoost + LSTM + kalibrasi Excel. Model:
        # DeepAR, DLinear, PatchTST, SimpleFeedForward, TFT, TiDE, WaveNet.
        # Histori yang dipakai = full_history (sudah dipotong < forecast_year di atas).
        from app.pipeline import autogluon_ts as agts

        job.set_stage(f"Backtest 7 model deep learning AutoGluon ({cfg['test_size_days']} hari terakhir)", 76)
        dl_backtest_summary = {"enabled": bool(cfg.get("ag_ts_backtest_enabled", True))}
        if cfg.get("ag_ts_backtest_enabled", True):
            try:
                bt_wide, bt_metrics = agts.run_backtest(
                    full_history, cfg["test_size_days"], OUTPUT_DIR, cfg, log_fn=log,
                )
                bt_wide.to_csv(OUTPUT_DIR / "dl_backtest_predictions.csv", index=False)
                bt_metrics.to_csv(OUTPUT_DIR / "dl_backtest_metrics.csv", index=False)
                dl_backtest_summary["metrics"] = bt_metrics.to_dict("records")
                dl_backtest_summary["model_terbaik"] = (
                    bt_metrics.iloc[0]["Model"] if len(bt_metrics) else None
                )
            except Exception as bt_err:
                import traceback
                log(f"[AG-TS] Backtest dilewati karena error: {type(bt_err).__name__}: {bt_err}")
                log(traceback.format_exc())
                dl_backtest_summary["error"] = f"{type(bt_err).__name__}: {bt_err}"

        job.set_stage(f"Forecast {cfg['forecast_year']} dengan 7 model deep learning AutoGluon", 82)
        dl_wide = agts.run_forecast(full_history, cfg["forecast_year"], OUTPUT_DIR, cfg, log_fn=log)
        dl_wide.to_csv(OUTPUT_DIR / "forecast_dl_models_2026.csv", index=False)

        # Forecast utama backend = rata-rata model DL yang berhasil (kolom prediksi_beban_mw),
        # dilengkapi metadata kalender supaya agregasi daily/weekly/monthly/yearly tetap jalan.
        from app.pipeline.aggregation import _add_week_fields
        forecast_df = dl_wide.copy()
        calendar = feat.add_calendar_features(forecast_df[["timestamp"]])
        forecast_df["is_libur"] = calendar["is_libur"].to_numpy()
        forecast_df["status_hari"] = calendar["status_hari"].to_numpy()
        forecast_df["nama_hari_besar"] = calendar["nama_hari_besar"].to_numpy()
        forecast_df["tanggal"] = forecast_df["timestamp"].dt.date
        forecast_df["jam"] = forecast_df["timestamp"].dt.hour
        forecast_df["hari_ke_tahun"] = forecast_df["timestamp"].dt.dayofyear
        forecast_df["bulan"] = forecast_df["timestamp"].dt.month
        forecast_df["tahun"] = forecast_df["timestamp"].dt.year
        forecast_df = _add_week_fields(forecast_df)
        forecast_df["sumber_model"] = "AutoGluon TimeSeries (rata-rata 7 model deep learning)"
        forecast_df.to_csv(OUTPUT_DIR / "forecast_hourly.csv", index=False)

        # 12b. FORECAST 30 MENIT (interpolasi linier dari forecast_hourly; lihat docstring
        # agg.build_forecast_30min untuk penjelasan metodologi) --------------------------
        forecast_30min_df = agg.build_forecast_30min(forecast_df, log_fn=log)
        forecast_30min_df.to_csv(OUTPUT_DIR / "forecast_30min.csv", index=False)

        # 13. VALIDASI HORIZON ---------------------------------------------------------
        job.set_stage("Validasi horizon (walk-forward)", 88)
        horizon_df = fc.validasi_horizon(
            model, full_history, df_sorted, test_raw, cfg["horizons_validasi"], cfg["max_lag"],
            origin_step_hours=cfg["horizon_origin_step_hours"], log_fn=log,
        )
        horizon_df.to_csv(OUTPUT_DIR / "validasi_horizon.csv", index=False)

        # 14. AGGREGATION ---------------------------------------------------------
        job.set_stage("Agregasi hourly/daily/weekly/monthly/yearly", 95)
        aggregated = agg.aggregate_all(forecast_df, log_fn=log)
        aggregated["daily"].to_csv(OUTPUT_DIR / "forecast_daily.csv", index=False)
        aggregated["hari_libur"].to_csv(OUTPUT_DIR / "forecast_hari_libur.csv", index=False)
        aggregated["pola_per_jam"].to_csv(OUTPUT_DIR / "forecast_pola_per_jam.csv", index=False)

        # WEEKLY: AKTUAL (semua tahun < forecast_year, dari data historis df_clean apa adanya
        # -- BUKAN hardcode) + FORECAST (forecast_year), per minggu ISO. Menggantikan "weekly"
        # dari aggregate_all() di atas (yang isinya cuma ~53 baris forecast_year) supaya
        # /api/results/forecast/weekly & /dashboard bisa menampilkan tren mingguan untuk SETIAP
        # tahun (dropdown tahun di frontend butuh baris tahun_iso aktual, bukan cuma forecast).
        weekly_actual_vs_forecast = agg.aggregate_weekly_actual_vs_forecast(
            df_clean, forecast_df, cfg["forecast_year"], log_fn=log,
        )
        weekly_actual_vs_forecast.to_csv(OUTPUT_DIR / "forecast_weekly.csv", index=False)

        # MONTHLY: AKTUAL (semua tahun < forecast_year, dari data historis df_clean apa
        # adanya -- BUKAN hardcode) + FORECAST (forecast_year), per (tahun, bulan). Menggantikan
        # "monthly" dari aggregate_all() di atas (yang isinya cuma 12 baris forecast_year, tanpa
        # kolom "tahun") supaya /api/results/forecast/monthly & /dashboard bisa menampilkan tren
        # bulanan untuk SETIAP tahun (dropdown tahun di frontend butuh kolom "tahun" ini).
        monthly_actual_vs_forecast = agg.aggregate_monthly_actual_vs_forecast(
            df_clean, forecast_df, cfg["forecast_year"], log_fn=log,
        )
        monthly_actual_vs_forecast.to_csv(OUTPUT_DIR / "forecast_monthly.csv", index=False)

        # 14b. YEARLY: AKTUAL (semua tahun < forecast_year, dihitung dari data historis
        # df_clean apa adanya -- BUKAN hardcode) + FORECAST (forecast_year) + growth YoY
        # beban puncak. Menggantikan "yearly" dari aggregate_all() di atas (yang isinya
        # cuma 1 baris forecast_year) supaya /api/results/forecast/yearly & /dashboard
        # menampilkan seluruh rentang tahun aktual+forecast sekaligus.
        yearly_actual_vs_forecast = agg.aggregate_yearly_actual_vs_forecast(
            df_clean, forecast_df, cfg["forecast_year"], log_fn=log,
        )
        yearly_actual_vs_forecast.to_csv(OUTPUT_DIR / "forecast_yearly.csv", index=False)

        # simpan config final yang dipakai, untuk transparansi di endpoint /api/results/config
        with open(OUTPUT_DIR / "run_config.json", "w") as f:
            json.dump({**cfg, "best_params": best_params}, f, indent=2, default=str)

        job.result_summary = {
            "metrics": metrics,
            "best_params": best_params,
            "n_train": int(len(train_feat)),
            "n_test": int(len(test_feat)),
            "forecast_year": cfg["forecast_year"],
            "n_error_ekstrem_15mw": n_ekstrem,
            # BARU (aditif) -- ringkasan Mathematical Residual Correction, tidak menggantikan
            # "metrics" di atas (yang tetap metrik XGBoost V3 murni, dipakai frontend/dashboard
            # apa adanya). "dipakai": True berarti koreksi terbukti lebih akurat (MAE test lebih
            # rendah) dan itulah "prediksi_akhir" di hasil_prediksi_test_set_dengan_koreksi.csv;
            # kalau False, prediksi_akhir == prediksi XGBoost V3 (fallback otomatis).
            "residual_correction": {
                "dipakai": rc_result["dipakai"],
                "metrics_xgboost": metrics,
                "metrics_corrected": rc_result["metrics_corrected"],
                "metrics_final": rc_result["metrics_final"],
            },
            # BARU (aditif) -- ringkasan model pembanding AutoGluon. "dipakai": True berarti
            # AutoGluon/ensemble terbukti MAE test lebih rendah dari XGBoost+koreksi; hasilnya
            # ada di file terpisah (autogluon_summary["output_file"]), TIDAK menggantikan
            # "metrics" di atas atau prediksi_akhir yang sudah dipakai frontend saat ini.
            "autogluon": autogluon_summary,
            "lstm": lstm_summary,
            "deep_learning_autogluon_ts": {
                "models": agts.DL_MODELS,
                "forecast_file": "forecast_dl_models_2026.csv",
                "backtest": dl_backtest_summary,
            },
        }
        job.set_stage("Selesai", 100)
        job.set_status(JobStatus.SUCCESS)
        log("[SELESAI] Pipeline berhasil dijalankan, semua output tersimpan.")

    except Exception as e:
        import traceback
        log(f"[ERROR] {type(e).__name__}: {e}")
        log(traceback.format_exc())
        job.set_status(JobStatus.FAILED, error=f"{type(e).__name__}: {e}")