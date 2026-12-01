"""
Konfigurasi global backend.
Nilai-nilai ini mem-porting `CONFIG`, `FEATURES`, `TARGET`, `TARGET_ASLI` dari notebook
pipeline_prediksi_beban_listrik_FINAL_AUDIT.ipynb apa adanya, supaya logika pipeline
(cleaning -> split -> missing value -> feature engineering -> train -> forecast -> agregasi)
identik dengan yang sudah divalidasi di notebook.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
OUTPUT_DIR = STORAGE_DIR / "output"
GRAFIK_DIR = OUTPUT_DIR / "grafik"
MODEL_PATH = OUTPUT_DIR / "model_xgboost_beban_listrik.pkl"
JOBS_DB_PATH = STORAGE_DIR / "jobs.json"

# Direktori model AutoGluon (BARU, aditif). Terpisah dari MODEL_PATH (XGBoost) supaya
# tidak ada file lama yang tertimpa.
AUTOGLUON_MODEL_DIR = OUTPUT_DIR / "autogluon_model"

# --- FITUR CUACA HISTORIS (baru, aditif -- lihat app/pipeline/weather_features.py &
# app/pipeline/weather_experiment.py). Direktori terpisah dari OUTPUT_DIR/MODEL_PATH
# supaya eksperimen cuaca TIDAK PERNAH menimpa file pipeline lama (data_bersih.csv,
# evaluasi_model.csv, model_xgboost_beban_listrik.pkl, dst).
WEATHER_HISTORICAL_DIR = STORAGE_DIR / "weather_historis"
WEATHER_EXPERIMENT_DIR = OUTPUT_DIR / "weather_experiment"

for d in (STORAGE_DIR, UPLOAD_DIR, OUTPUT_DIR, GRAFIK_DIR, WEATHER_HISTORICAL_DIR, WEATHER_EXPERIMENT_DIR):
    os.makedirs(d, exist_ok=True)

DEFAULT_CONFIG = {
    "output_dir": str(OUTPUT_DIR),
    "test_size_days": 150,
    "max_lag": 720,
    # Rentang wajar beban (MW). Disesuaikan untuk dataset Beban Provinsi RIAU (2021-2025):
    # beban aktual sudah rutin di 450-1150 MW (tumbuh dari tahun ke tahun), jadi ambang lama
    # (1-500) SALAH untuk dataset ini -- akan membuang mayoritas data asli sebagai "tidak wajar".
    # min=50 tetap menyaring sensor error (nilai 0/negatif), max=2000 memberi ruang pertumbuhan
    # sekaligus menyaring lonjakan ekstrem yang jelas keliru (mis. >1470 MW yang cuma muncul sekali).
    "beban_min_valid": 50,
    "beban_max_valid": 2000,
    # gap <= ambang ini (jam) boleh diinterpolasi; gap lebih panjang dibiarkan NaN
    "max_gap_interpolasi_jam": 24,
    "forecast_year": 2026,
    "horizons_validasi": [1, 24, 48, 72, 168],
    "horizon_origin_step_hours": 24,
    "random_state": 42,
    # tuning XGBoost (walk-forward TimeSeriesSplit) -- bisa dikecilkan lewat request body /api/train
    "n_iter_search": 0,
    "cv_splits": 0,
    # early stopping dipakai di SETIAP fold walk-forward (bukan hanya di fit final)
    "early_stopping_rounds": 100,
    "n_estimators_max": 2200,
    # objective yang dibandingkan secara head-to-head lewat walk-forward CV di atas
    "objectives_to_compare": ["reg:squarederror"],
    # Forecast-only annual peak calibration. Fitted strictly from completed years
    # before forecast_year; it never changes TEST metrics or TEST actual values.
    "forecast_peak_trend_enabled": True,
    "forecast_peak_trend_tail_quantile": 0.95,
    "forecast_peak_trend_max_growth_cap_pct": 7.0,

    # --- AUTOGLUON (BARU, ADITIF) -----------------------------------------------------
    # Model pembanding/ensemble opsional -- dilatih HANYA di atas train_feat (test set
    # sama sekali tidak disentuh saat fit/tuning AutoGluon, prinsipnya sama seperti
    # XGBoost di atas). Hasilnya dibandingkan head-to-head (MAE test) dengan XGBoost+
    # koreksi; hanya dipakai kalau MAE-nya TERBUKTI lebih rendah, dan ditulis ke FILE
    # BARU (autogluon_comparison.csv, hasil_prediksi_test_set_dengan_autogluon.csv) --
    # tidak pernah menimpa file/endpoint lama. Model XGBoost tetap satu-satunya yang
    # dipakai untuk forecast rekursif hourly (forecast.py) di versi ini.
    # Set autogluon_enabled=False untuk mematikan sepenuhnya (perilaku pipeline lama).
    "autogluon_enabled": True,
    "autogluon_time_limit": 300,             # detik, batas waktu training AutoGluon
    "autogluon_presets": "medium_quality",   # "medium_quality" | "good_quality" | "best_quality" | "high_quality"
    "autogluon_eval_metric": "mean_absolute_error",

    # --- LSTM (BARU, ADITIF) ------------------------------------------------------------
    # Model pembanding time-series yang ditraining hanya di atas train_feat.
    # Dijalankan secara opsional untuk membandingkan akurasi dengan XGBoost/AutoGluon.
    # Diaktifkan default agar hasil LSTM ikut tampil di dashboard perbandingan model.
    "lstm_enabled": True,
    # 48 langkah pada data 30-menit = window historis 24 jam.
    "lstm_time_steps": 48,
    "lstm_hidden_size": 64,
    "lstm_epochs": 30,
    "lstm_learning_rate": 1e-3,
    "lstm_batch_size": 64,
    # LSTM production forecast 2026 (hourly recursive)
    "lstm_forecast_time_steps": 48,
    "lstm_forecast_hidden_size": 64,
    "lstm_forecast_epochs": 30,
    "lstm_forecast_learning_rate": 1e-3,
    "lstm_forecast_batch_size": 64,
    # Excel 2026 is used as reference/calibration target after both models forecast.
    "excel_reference_calibration_enabled": True,

    # --- AUTOGLUON TIMESERIES: 7 MODEL DEEP LEARNING (forecast utama) ------------------
    # DeepAR, DLinear, PatchTST, SimpleFeedForward, TFT, TiDE, WaveNet.
    # Training berat -> sebaiknya pakai GPU. Kecilkan ag_ts_max_epochs / time_limit untuk uji cepat.
    "ag_ts_backtest_enabled": True,      # backtest di test_size_days terakhir -> tabel metrik
    "ag_ts_context_length": 336,         # jam histori yang dilihat model (336 = 14 hari)
    "ag_ts_max_epochs": 20,
    "ag_ts_batch_size": 64,
    "ag_ts_time_limit_backtest": 1800,   # detik, total untuk 7 model
    "ag_ts_time_limit_forecast": 3600,   # detik, total untuk 7 model
}

FEATURES = [
    "jam",
    "hari",
    "bulan",
    "tahun",
    "hari_dlm_minggu",
    "minggu_ke",
    "hari_ke_tahun",
    "is_weekend",
    "is_libur",
    "jarak_ke_libur",
    "is_ramadan",
    "jam_sin",
    "jam_cos",
    "dow_sin",
    "dow_cos",
    "bulan_sin",
    "bulan_cos",
    "doy_sin",
    "doy_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "lag_24",
    "lag_48",
    "lag_72",
    "lag_168",
    "lag_336",
    "lag_720",
    "diff_1",
    "diff_24",
    "diff_168",
    "diff_336",
    "diff_720",
    "trend_short_long",
    "trend_ewm",
    "roll_mean_3",
    "roll_std_3",
    "roll_min_3",
    "roll_max_3",
    "roll_median_3",
    "roll_mean_6",
    "roll_std_6",
    "roll_min_6",
    "roll_max_6",
    "roll_median_6",
    "roll_mean_12",
    "roll_std_12",
    "roll_min_12",
    "roll_max_12",
    "roll_median_12",
    "roll_mean_24",
    "roll_std_24",
    "roll_min_24",
    "roll_max_24",
    "roll_median_24",
    "roll_mean_168",
    "roll_std_168",
    "roll_min_168",
    "roll_max_168",
    "roll_median_168",
    "roll_mean_48",
    "roll_std_48",
    "roll_min_48",
    "roll_max_48",
    "roll_median_48",
    "roll_q25_48",
    "roll_q75_48",
    "roll_mean_72",
    "roll_std_72",
    "roll_min_72",
    "roll_max_72",
    "roll_median_72",
    "roll_q25_72",
    "roll_q75_72",
    "roll_q25_3",
    "roll_q75_3",
    "roll_q25_6",
    "roll_q75_6",
    "roll_q25_12",
    "roll_q75_12",
    "roll_q25_24",
    "roll_q75_24",
    "roll_q25_168",
    "roll_q75_168",
    "pct_change_2",
    "pct_change_24",
    "pct_change_168",
    "pct_change_336",
    "pct_change_720",
    "ewm_3",
    "ewm_12",
    "ewm_24",
    # V7 ramp/regime features
    "ramp_up_3h", "ramp_down_3h", "ramp_abs_3h", "ramp_net_3h",
    "ramp_up_6h", "ramp_abs_6h", "accel_abs", "volatility_ratio_6",
    "ramp_ratio_3", "is_peak", "is_evening_transition",
    "is_morning_transition", "is_night_transition", "evening_ramp_abs",
    "evening_ramp_down", "peak_ramp_abs", "peak_level_gap",
    "seasonal_mean_weighted", "lag1_vs_seasonal_weighted", "ramp_regime"
]

# Fitur spike-aware V4. Dihitung dari lag/rolling masa lalu saja dan dipakai
# oleh lapisan residual/rebound correction, bukan untuk mengubah parameter XGBoost V3.
SPIKE_AWARE_FEATURES = [
    "lag_4", "delta_1h", "delta_2h", "delta_3h", "accel_1h", "accel_2h",
    "delta1_z6", "accel_z6", "level_gap_roll3", "level_gap_roll6", "level_gap_z6",
    "seasonal_mean_24_168", "seasonal_median_24_168", "lag1_vs_seasonal", "seasonal_spread",
]

TARGET = "beban_mw"
TARGET_ASLI = "beban_mw_asli"

# ---------------------------------------------------------------------------
# FITUR CUACA HISTORIS (baru, ADITIF -- TIDAK ditambahkan ke FEATURES di atas,
# supaya pipeline produksi (runner.py) & model lama TIDAK berubah sama sekali).
# Dipakai HANYA oleh app/pipeline/weather_experiment.py untuk melatih & menguji
# kandidat model "XGBoost + cuaca" secara terpisah dari model produksi.
# ---------------------------------------------------------------------------
WEATHER_FEATURES = [
    "weather_tavg", "weather_tmin", "weather_tmax", "weather_prcp",
    "weather_wspd", "weather_pres", "weather_tsun",
    "is_hujan", "is_panas",
]
# Kombinasi lengkap dipakai HANYA untuk melatih model kandidat di weather_experiment.py.
FEATURES_WITH_WEATHER = FEATURES + WEATHER_FEATURES

# Ambang presipitasi (mm/hari) untuk menandai is_hujan=1. >0 mm = ada presipitasi
# terukur pada hari itu (BMKG mencatat "hujan sangat ringan" mulai dari sini).
WEATHER_HUJAN_PRCP_MM = 0.0
# Ambang suhu maksimum harian (deg C) untuk menandai is_panas=1. Disamakan dengan
# ambang "Panas Terik" yang SUDAH dipakai di app/pipeline/weather.py:_map_bmkg_condition
# (suhu_celsius >= 33) supaya definisi "panas" konsisten di seluruh sistem.
WEATHER_PANAS_TMAX_C = 33.0

# Kolom wajib pada CSV cuaca historis (format Meteostat/BMKG harian). Kolom lain
# (mis. snow, wdir, wpgt) diabaikan kalau ada, TIDAK menyebabkan error.
WEATHER_CSV_REQUIRED_COLUMNS = ["date", "tavg", "tmin", "tmax", "prcp", "wspd", "pres", "tsun"]

CORS_ORIGINS = [
    "http://localhost:5173",   # default Vite dev server
    "http://127.0.0.1:5173",
    "http://localhost:4173",   # vite preview
]

# ---------------------------------------------------------------------------
# INTEGRASI CUACA (BMKG) UNTUK PENYESUAIAN PREDIKSI BEBAN PER JAM
# ---------------------------------------------------------------------------
# Koefisien pengali awal di atas hasil prediksi XGBoost (prediksi_cuaca =
# prediksi_xgboost x koefisien_cuaca). Nilai di bawah ini bisa diubah kapan
# saja TANPA retraining model apapun -- ini murni lapisan penyesuaian di luar
# model. Nilai BUKAN hasil kalkulasi dari data test model.
# Dikalibrasi ulang dari data historis nyata (beban aktual 2025 x cuaca harian
# CUACA_2025.csv), lihat calibrate_weather_coefficients.py di root project untuk
# metodologi & cara mengulang kalibrasi kalau data cuaca tahun baru sudah tersedia.
# Metodologi: koefisien = rata-rata rasio (beban_aktual / baseline_kalender_tanpa_cuaca)
# dikelompokkan per kondisi cuaca, baseline = median beban pada (bulan, jam, is_weekend)
# yang sama secara leave-one-day-out. Kedua koefisien non-Cerah signifikan secara
# statistik (t-test dua sampel vs Cerah, p < 0.0001), tapi besarannya jauh lebih kecil
# dari asumsi awal (0.97/1.05) -- efek cuaca terhadap beban Bintan nyata tapi kecil
# (~1-2%), tidak sebesar pola kalender (jam, hari kerja/libur) yang sudah ditangkap XGBoost.
WEATHER_COEFFICIENTS = {
    "Cerah": 1.00,
    "Hujan": 0.99,        # sebelumnya 0.97 (tebakan awal, belum dikalibrasi)
    "Panas Terik": 1.02,  # sebelumnya 1.05 (tebakan awal, belum dikalibrasi)
}

# Kelompok waktu (jam, format 24-jam) yang dipakai untuk memetakan prakiraan
# cuaca (mis. dari BMKG, yang datang per 3 jam) ke label yang lebih ringkas
# untuk FE. Jam 00 dipetakan ke blok "18-24" (dianggap representasi jam ke-24
# / akhir blok malam), lihat app/pipeline/weather.py:get_time_block().
BMKG_TIME_BLOCKS = {
    "01-07": {"start_hour": 1, "end_hour": 7},
    "08-12": {"start_hour": 8, "end_hour": 12},
    "13-17": {"start_hour": 13, "end_hour": 17},
    "18-24": {"start_hour": 18, "end_hour": 24},
}

# Integrasi API resmi BMKG (data.bmkg.go.id) -- endpoint publik terverifikasi:
#   GET https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4=<kode_wilayah_adm4>
# Kode wilayah adm4 (kelurahan/desa, mengacu Kepmendagri 100.1.1-6117/2022)
# di bawah ini dipilih mewakili area beban PLN UP2D Riau di Kota Pekanbaru, Riau:
#   21.01.06.1008 = Kelurahan Kijang Kota, Kec. Bintan Timur (pusat kota/ekonomi
#   utama Kabupaten Bintan, Kijang Kota). Ubah lewat env var BMKG_ADM4_CODE kapan saja kalau
#   titik lokasi yang lebih representatif sudah ditentukan (mis. per gardu induk).
BMKG_API_BASE_URL = "https://api.bmkg.go.id/publik/prakiraan-cuaca"
BMKG_ADM4_CODE = os.environ.get("BMKG_ADM4_CODE", "21.01.06.1008")
