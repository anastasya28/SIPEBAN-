"""EKSPERIMEN: MODEL LAMA (tanpa cuaca) vs XGBOOST + FITUR CUACA HISTORIS 2025 (baru, ADITIF).

Modul ini SAMA SEKALI TIDAK menyentuh:
  - app/pipeline/runner.py (pipeline produksi / endpoint POST /api/train)
  - app/config.py:MODEL_PATH (model_xgboost_beban_listrik.pkl, model produksi)
  - file-file di STORAGE_DIR/output/*.csv yang dipakai endpoint /api/results/* & frontend
    (evaluasi_model.csv, baseline_comparison.csv, forecast_hourly.csv, dst.)
Semua output eksperimen ini ditulis ke app/config.py:WEATHER_EXPERIMENT_DIR
(storage/output/weather_experiment/), folder terpisah -- supaya endpoint & frontend yang
sudah ada tetap membaca file yang sama persis seperti sebelumnya.

Alur (identik dengan runner.py: cleaning -> sort -> split -> missing value -> feature
engineering -> train -> test -> evaluasi), BEDA-nya hanya dua hal:
  1. Periode TEST dipaksa = tahun kalender 2025 penuh (bukan N hari terakhir dari data),
     karena instruksi eksplisit meminta perbandingan "pada periode 2025" -- satu-satunya
     tahun yang datanya benar-benar tersedia (CUACA_2025.csv).
  2. Dua model dilatih dengan SPLIT & DATA TRAIN/TEST YANG SAMA PERSIS, bedanya hanya
     daftar fitur: FEATURES (model lama) vs FEATURES_WITH_WEATHER (model + cuaca).

Tidak ada leakage antar baris: fitur cuaca hari X dipakai untuk jam 00-23 hari X yang sama
(instruksi eksplisit soal cara pakai data cuaca harian), dan test set 2025 tidak pernah
dipakai untuk melatih kedua model (train = seluruh histori SEBELUM 1 Jan 2025 saja).
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from app.config import (
    DEFAULT_CONFIG,
    FEATURES,
    FEATURES_WITH_WEATHER,
    OUTPUT_DIR,
    TARGET,
    WEATHER_EXPERIMENT_DIR,
)
from app.pipeline import features as feat
from app.pipeline import model as mdl
from app.pipeline import preprocessing as prep
from app.pipeline import weather_features as wxf

TEST_PERIOD_START = pd.Timestamp("2025-01-01 00:00:00")
TEST_PERIOD_END_EXCLUSIVE = pd.Timestamp("2026-01-01 00:00:00")


def _log(job, message: str):
    print(message)
    if job is not None:
        job.log(message)


def _load_base_cleaned_data(beban_csv_path: str = None, cfg: dict = None, log_fn=print) -> pd.DataFrame:
    """Ambil data beban yang SUDAH bersih (kolom timestamp, beban_mw), tanpa mengarang apa pun.

    - Kalau `beban_csv_path` diberikan: dibaca sebagai data MENTAH (kolom timestamp, beban_mw
      apa adanya, mis. hasil /api/upload), lalu dibersihkan lewat prep.cleaning_dasar() --
      identik dengan langkah 2 di runner.py.
    - Kalau tidak diberikan: pakai storage/output/data_bersih.csv yang SUDAH dihasilkan pipeline
      produksi (runner.py) sebelumnya -- ini data historis nyata yang sama yang dipakai model
      lama, bukan data baru/karangan.
    """
    if beban_csv_path:
        df_raw = pd.read_csv(beban_csv_path)
        df_clean = prep.cleaning_dasar(
            df_raw, cfg["beban_min_valid"], cfg["beban_max_valid"], log_fn=log_fn,
        )
        return df_clean

    fallback_path = OUTPUT_DIR / "data_bersih.csv"
    if not fallback_path.exists():
        raise FileNotFoundError(
            f"'{fallback_path}' belum ada. Jalankan training pipeline lama lewat POST /api/train "
            f"minimal sekali dulu (supaya ada data historis bersih untuk eksperimen ini), atau "
            f"kirim `beban_csv_path` eksplisit ke run_weather_experiment()."
        )
    df_clean = pd.read_csv(fallback_path)
    df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], errors="coerce")
    log_fn(f"[DATA] Memakai data bersih yang sudah ada: '{fallback_path}' ({len(df_clean):,} baris).")
    return df_clean


def run_weather_experiment(
    job=None,
    beban_csv_path: str = None,
    weather_dir: str = None,
    config_overrides: dict = None,
) -> dict:
    cfg = {**DEFAULT_CONFIG, **(config_overrides or {})}
    log_fn = lambda m: _log(job, m)  # noqa: E731

    if job is not None:
        job.set_stage("Memuat data beban bersih", 5)
    log_fn("[EKSPERIMEN CUACA] Mulai: model lama vs XGBoost+cuaca, periode uji = tahun 2025.")

    # 1. DATA BEBAN BERSIH ---------------------------------------------------
    df_clean = _load_base_cleaned_data(beban_csv_path, cfg, log_fn=log_fn)

    # 2. SORT + REINDEX PER JAM (identik app/pipeline/preprocessing.py, tidak diubah) ------
    if job is not None:
        job.set_stage("Sort timestamp & reindex per jam", 12)
    df_sorted = prep.sort_timestamp(df_clean, log_fn=log_fn)

    # 3. SPLIT: TEST = TAHUN 2025 PENUH, TRAIN = SEMUA DATA SEBELUM 2025 --------------------
    if job is not None:
        job.set_stage("Split train (< 2025) / test (tahun 2025)", 18)
    train_raw = df_sorted[df_sorted["timestamp"] < TEST_PERIOD_START].copy().reset_index(drop=True)
    test_raw = df_sorted[
        (df_sorted["timestamp"] >= TEST_PERIOD_START) & (df_sorted["timestamp"] < TEST_PERIOD_END_EXCLUSIVE)
    ].copy().reset_index(drop=True)

    if len(train_raw) == 0:
        raise ValueError("Tidak ada data historis SEBELUM 2025-01-01 untuk melatih model (train kosong).")
    if len(test_raw) == 0:
        raise ValueError(
            "Tidak ada data historis pada tahun 2025 (test kosong) -- pastikan data beban "
            "mencakup periode 2025 sebelum menjalankan eksperimen ini."
        )
    log_fn(f"[SPLIT 2025] Train (< 2025-01-01) = {len(train_raw):,} jam | "
           f"Test (2025 penuh) = {len(test_raw):,} jam")

    # 4. HANDLE MISSING VALUE (identik app/pipeline/preprocessing.py, tidak diubah) --------
    if job is not None:
        job.set_stage("Menangani missing value", 25)
    train_raw = prep.handle_missing_value(
        train_raw, seed_tail=None, allow_backward=True,
        max_gap=cfg["max_gap_interpolasi_jam"], log_fn=log_fn,
    )
    train_seed_tail = train_raw.tail(cfg["max_lag"])
    test_raw = prep.handle_missing_value(
        test_raw, seed_tail=train_seed_tail, allow_backward=False,
        max_gap=cfg["max_gap_interpolasi_jam"], log_fn=log_fn,
    )

    # 5. FEATURE ENGINEERING DASAR (kalender + lag/rolling, identik untuk KEDUA model) -------
    if job is not None:
        job.set_stage("Feature engineering kalender + lag/rolling", 32)
    train_feat = feat.add_calendar_features(train_raw)
    train_feat = feat.add_lag_rolling_features(train_feat, buffer=None)
    train_feat = train_feat.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)

    buffer = train_raw.tail(cfg["max_lag"])
    test_feat = feat.add_calendar_features(test_raw)
    test_feat = feat.add_lag_rolling_features(test_feat, buffer=buffer)
    test_feat = test_feat.dropna(subset=FEATURES + [TARGET]).reset_index(drop=True)
    log_fn(f"[FEATURE ENGINEERING] Train siap: {train_feat.shape}, Test (2025) siap: {test_feat.shape}")

    # 6. GABUNG FITUR CUACA HISTORIS (baru) -- HANYA menambah kolom weather_*/is_hujan/is_panas,
    #    TIDAK mengubah/menghapus baris (dropna DI ATAS sudah selesai, jadi baris train/test
    #    dijamin SAMA PERSIS antara model lama & model+cuaca -- perbandingan adil). ------------
    if job is not None:
        job.set_stage("Merge fitur cuaca historis (2025)", 40)
    train_feat = wxf.add_weather_features(train_feat, weather_dir=weather_dir, log_fn=log_fn)
    test_feat = wxf.add_weather_features(test_feat, weather_dir=weather_dir, log_fn=log_fn)

    # 7a. TRAIN & EVALUASI MODEL LAMA (FEATURES saja, TANPA cuaca) ---------------------------
    if job is not None:
        job.set_stage("Training model LAMA (tanpa cuaca)", 55)
    log_fn("[MODEL LAMA] Training dengan FEATURES lama (tanpa fitur cuaca)...")
    model_lama, params_lama, _ = mdl.train_xgboost(
        train_feat, random_state=cfg["random_state"], n_iter=cfg["n_iter_search"],
        cv_splits=cfg["cv_splits"], early_stopping_rounds=cfg["early_stopping_rounds"],
        n_estimators_max=cfg["n_estimators_max"], objectives=cfg["objectives_to_compare"],
        log_fn=log_fn, feature_cols=FEATURES,
    )
    hasil_test_lama, pred_lama, y_test_asli = mdl.predict_test(
        model_lama, test_feat, log_fn=log_fn, feature_cols=FEATURES,
    )

    # 7b. TRAIN & EVALUASI MODEL + CUACA (FEATURES_WITH_WEATHER) -----------------------------
    if job is not None:
        job.set_stage("Training model + CUACA 2025", 70)
    log_fn("[MODEL + CUACA] Training dengan FEATURES + fitur cuaca historis 2025...")
    model_cuaca, params_cuaca, _ = mdl.train_xgboost(
        train_feat, random_state=cfg["random_state"], n_iter=cfg["n_iter_search"],
        cv_splits=cfg["cv_splits"], early_stopping_rounds=cfg["early_stopping_rounds"],
        n_estimators_max=cfg["n_estimators_max"], objectives=cfg["objectives_to_compare"],
        log_fn=log_fn, feature_cols=FEATURES_WITH_WEATHER,
    )
    hasil_test_cuaca, pred_cuaca, y_test_asli_2 = mdl.predict_test(
        model_cuaca, test_feat, log_fn=log_fn, feature_cols=FEATURES_WITH_WEATHER,
    )

    # 8. EVALUASI -- MASK & AKTUAL SAMA PERSIS untuk kedua model (adil, apple-to-apple) -------
    if job is not None:
        job.set_stage("Evaluasi & perbandingan metrik", 85)
    mask_valid = ~y_test_asli.isna().values
    n_dikecualikan = int((~mask_valid).sum())
    if n_dikecualikan > 0:
        log_fn(f"[EVALUASI] {n_dikecualikan:,} baris test 2025 dikecualikan (aktual hasil interpolasi).")

    log_fn("[EVALUASI] Model LAMA (tanpa cuaca):")
    metrics_lama = mdl.evaluate(y_test_asli.values[mask_valid], pred_lama[mask_valid], log_fn=log_fn)
    log_fn("[EVALUASI] Model + CUACA 2025:")
    metrics_cuaca = mdl.evaluate(y_test_asli_2.values[mask_valid], pred_cuaca[mask_valid], log_fn=log_fn)

    perbandingan = pd.DataFrame([
        {"Model": "XGBoost (lama, tanpa cuaca)", **metrics_lama},
        {"Model": "XGBoost + Cuaca 2025", **metrics_cuaca},
    ])[["Model", "MAE", "RMSE", "MAPE", "R2", "MSE"]]

    # 9. ATURAN KEPUTUSAN: kandidat baru dipakai HANYA jika R2 naik DAN MAE turun -----------
    is_better = (metrics_cuaca["R2"] > metrics_lama["R2"]) and (metrics_cuaca["MAE"] < metrics_lama["MAE"])
    delta_mae = metrics_cuaca["MAE"] - metrics_lama["MAE"]
    delta_r2 = metrics_cuaca["R2"] - metrics_lama["R2"]
    if is_better:
        log_fn(f"[KEPUTUSAN] Model + Cuaca 2025 LEBIH BAIK (R2 {delta_r2:+.4f}, MAE {delta_mae:+.4f} MW) "
               f"-> ditandai sebagai KANDIDAT model baru. Model produksi LAMA TIDAK diganti otomatis -- "
               f"perlu promosi manual (lihat model_candidate_xgboost_cuaca.pkl).")
    else:
        log_fn(f"[KEPUTUSAN] Model + Cuaca 2025 TIDAK lebih baik (R2 {delta_r2:+.4f}, MAE {delta_mae:+.4f} MW) "
               f"-> model produksi LAMA DIPERTAHANKAN, kandidat cuaca TIDAK dipakai.")

    # 10. SIMPAN OUTPUT -- SEMUA ke WEATHER_EXPERIMENT_DIR (folder terpisah, tidak menimpa
    #     file pipeline produksi apa pun) -------------------------------------------------
    if job is not None:
        job.set_stage("Menyimpan hasil eksperimen", 95)
    perbandingan.to_csv(WEATHER_EXPERIMENT_DIR / "perbandingan_model_2025.csv", index=False)

    detail = test_feat[["timestamp"]].copy()
    detail["aktual"] = y_test_asli.values
    detail["prediksi_lama"] = pred_lama
    detail["prediksi_cuaca"] = pred_cuaca
    detail["error_lama"] = detail["aktual"] - detail["prediksi_lama"]
    detail["error_cuaca"] = detail["aktual"] - detail["prediksi_cuaca"]
    detail.to_csv(WEATHER_EXPERIMENT_DIR / "prediksi_test_2025_perbandingan.csv", index=False)

    fi_cuaca = mdl.feature_importance_xgb(model_cuaca, FEATURES_WITH_WEATHER, log_fn=log_fn)
    fi_cuaca.to_csv(WEATHER_EXPERIMENT_DIR / "feature_importance_model_cuaca.csv", index=False)

    summary = {
        "test_period": {"start": str(TEST_PERIOD_START.date()), "end_inclusive": "2025-12-31"},
        "n_train": int(len(train_feat)),
        "n_test": int(len(test_feat)),
        "n_test_valid_evaluasi": int(mask_valid.sum()),
        "metrics_model_lama": metrics_lama,
        "metrics_model_cuaca": metrics_cuaca,
        "delta_r2": float(delta_r2),
        "delta_mae": float(delta_mae),
        "is_model_cuaca_lebih_baik": bool(is_better),
        "keputusan": (
            "Model + Cuaca 2025 ditandai sebagai KANDIDAT (belum menggantikan model produksi "
            "secara otomatis)." if is_better else
            "Model produksi LAMA dipertahankan; model + cuaca 2025 TIDAK dipakai."
        ),
        "aturan_keputusan": "kandidat baru HANYA jika R2 naik DAN MAE turun dibanding model lama",
        "features_model_lama": FEATURES,
        "features_model_cuaca": FEATURES_WITH_WEATHER,
        "params_model_lama": params_lama,
        "params_model_cuaca": params_cuaca,
    }
    with open(WEATHER_EXPERIMENT_DIR / "ringkasan_eksperimen.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if is_better:
        joblib.dump(model_cuaca, WEATHER_EXPERIMENT_DIR / "model_candidate_xgboost_cuaca.pkl")
        log_fn(f"[SIMPAN] Model kandidat disimpan: "
               f"'{WEATHER_EXPERIMENT_DIR / 'model_candidate_xgboost_cuaca.pkl'}' "
               f"(TIDAK menimpa model produksi di app/config.py:MODEL_PATH).")

    log_fn("[EKSPERIMEN CUACA] Selesai.")
    if job is not None:
        job.result_summary = summary
        job.set_stage("Selesai", 100)
    return summary
