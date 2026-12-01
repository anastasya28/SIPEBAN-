"""FITUR CUACA HISTORIS UNTUK XGBOOST (baru, ADITIF).

Modul ini terpisah total dari app/pipeline/weather.py (yang berisi lapisan
penyesuaian koefisien BMKG pasca-prediksi untuk frontend, lihat app/config.py:
WEATHER_COEFFICIENTS). Modul ini TIDAK menyentuh weather.py, app/routers/weather.py,
app/pipeline/model.py's existing behaviour, app/pipeline/runner.py, ataupun model
produksi (model_xgboost_beban_listrik.pkl) -- semuanya tetap seperti semula.

Tujuan modul ini: menyediakan fitur cuaca historis (mis. dari CUACA_2025.csv,
sumber Meteostat/BMKG harian) sebagai kandidat fitur tambahan XGBoost, dipakai
HANYA oleh app/pipeline/weather_experiment.py.

Aturan penting (mengikuti instruksi):
  1. HANYA memakai data cuaca yang benar-benar diunggah/ada di
     app/config.py:WEATHER_HISTORICAL_DIR -- TIDAK PERNAH mengarang/mengisi
     nilai cuaca untuk tahun yang datanya tidak tersedia (mis. 2021-2024).
     Baris tanpa data cuaca cocok akan bernilai NaN (dibiarkan NaN, bukan 0
     atau rata-rata palsu) -- XGBoost secara native menangani NaN saat split
     (tidak perlu imputasi).
  2. Cuaca hanya tersedia HARIAN -> nilai cuaca tanggal X dipakai untuk SELURUH
     jam 00-23 pada tanggal X yang sama (sesuai instruksi eksplisit). Catatan:
     ini artinya nilai agregat harian (mis. tmax) baru "final" di akhir hari,
     jadi memakainya untuk jam-jam SEBELUM tmax tercapai pada hari yang sama
     adalah simplifikasi yang disengaja sesuai instruksi (bukan bug) -- bukan
     leakage ANTAR hari/antar baris uji vs latih.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import (
    WEATHER_CSV_REQUIRED_COLUMNS,
    WEATHER_HISTORICAL_DIR,
    WEATHER_HUJAN_PRCP_MM,
    WEATHER_PANAS_TMAX_C,
)

# Kolom mentah -> nama kolom fitur XGBoost (prefix weather_).
_RAW_TO_FEATURE = {
    "tavg": "weather_tavg",
    "tmin": "weather_tmin",
    "tmax": "weather_tmax",
    "prcp": "weather_prcp",
    "wspd": "weather_wspd",
    "pres": "weather_pres",
    "tsun": "weather_tsun",
}


def _read_one_weather_csv(path: str, log_fn=print) -> pd.DataFrame:
    """Baca satu file CSV cuaca harian (format kolom: date,tavg,tmin,tmax,prcp,wspd,pres,tsun,
    boleh ada kolom tambahan seperti snow/wdir/wpgt -- diabaikan). encoding='utf-8-sig' supaya
    BOM di awal header (mis. '\\ufeffdate') tidak membuat kolom 'date' gagal dikenali."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in WEATHER_CSV_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"[WEATHER] '{path}': kolom wajib hilang: {missing}. "
            f"Kolom wajib: {WEATHER_CSV_REQUIRED_COLUMNS}."
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=["date"])
    n_dropped = n_before - len(df)
    if n_dropped:
        log_fn(f"[WEATHER] '{path}': {n_dropped} baris dibuang (kolom 'date' tidak valid).")

    df["tanggal"] = df["date"].dt.date
    keep_cols = ["tanggal"] + [c for c in WEATHER_CSV_REQUIRED_COLUMNS if c != "date"]
    df = df[keep_cols].copy()

    for c in df.columns:
        if c != "tanggal":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    log_fn(f"[WEATHER] '{Path(path).name}': {len(df):,} hari terbaca "
           f"({df['tanggal'].min()} s.d. {df['tanggal'].max()}).")
    return df


def read_weather_csv(path: str, log_fn=print) -> pd.DataFrame:
    """API publik untuk membaca & memvalidasi satu file CSV cuaca historis (dipakai router
    upload untuk preview/validasi struktur kolom sebelum file diterima)."""
    return _read_one_weather_csv(path, log_fn=log_fn)


def load_weather_history(weather_dir: str | Path = None, log_fn=print) -> pd.DataFrame:
    """Baca SEMUA file *.csv cuaca historis nyata di `weather_dir` (default:
    app/config.py:WEATHER_HISTORICAL_DIR) dan gabungkan jadi satu DataFrame harian
    (kolom: tanggal, tavg, tmin, tmax, prcp, wspd, pres, tsun).

    TIDAK mengarang data untuk tanggal/tahun yang filenya tidak ada -- kalau direktori
    kosong, melempar FileNotFoundError dengan pesan jelas (bukan mengembalikan data
    kosong/dummy secara diam-diam).
    """
    weather_dir = Path(weather_dir) if weather_dir else WEATHER_HISTORICAL_DIR
    csv_paths = sorted(glob.glob(os.path.join(str(weather_dir), "*.csv")))
    if not csv_paths:
        raise FileNotFoundError(
            f"[WEATHER] Tidak ada file CSV cuaca historis ditemukan di '{weather_dir}'. "
            f"Unggah file cuaca harian nyata (mis. CUACA_2025.csv) ke direktori ini dulu -- "
            f"data cuaca historis TIDAK boleh dikarang."
        )

    frames = [_read_one_weather_csv(p, log_fn=log_fn) for p in csv_paths]
    combined = pd.concat(frames, ignore_index=True)

    n_before = len(combined)
    combined = combined.drop_duplicates(subset=["tanggal"], keep="first").sort_values("tanggal")
    n_dup = n_before - len(combined)
    if n_dup:
        log_fn(f"[WEATHER] {n_dup} baris tanggal duplikat antar-file dibuang (dipakai kemunculan pertama).")

    combined = combined.reset_index(drop=True)
    log_fn(f"[WEATHER] Total {len(combined):,} hari cuaca historis nyata siap dipakai "
           f"({combined['tanggal'].min()} s.d. {combined['tanggal'].max()}), dari {len(csv_paths)} file.")
    return combined


def merge_daily_weather_to_hourly(
    df: pd.DataFrame,
    weather_daily: pd.DataFrame,
    timestamp_col: str = "timestamp",
    log_fn=print,
) -> pd.DataFrame:
    """Merge fitur cuaca HARIAN ke data berbasis JAM berdasarkan tanggal (bukan jam-ke-jam,
    karena cuaca cuma tersedia harian) -- nilai cuaca tanggal X dipakai untuk seluruh jam
    00-23 pada tanggal X yang sama (join biasa berdasarkan tanggal, otomatis broadcast ke
    24 baris jam yang bertanggal sama).

    Baris dengan tanggal yang TIDAK ada di `weather_daily` (mis. tahun 2021-2024, karena
    data cuaca yang tersedia baru 2025) akan mendapat NaN pada seluruh kolom weather_* &
    is_hujan/is_panas -- TIDAK diisi/diinterpolasi/dikarang. XGBoost menangani NaN secara
    native saat split pohon, jadi ini aman dipakai langsung sebagai fitur training.
    """
    df = df.copy()
    df["_tanggal_join"] = pd.to_datetime(df[timestamp_col]).dt.date

    wx = weather_daily.rename(columns=_RAW_TO_FEATURE).copy()
    wx = wx.rename(columns={"tanggal": "_tanggal_join"})

    merged = df.merge(wx, on="_tanggal_join", how="left")

    # is_hujan / is_panas: indikator biner, TETAP NaN kalau data cuaca hari itu tidak
    # tersedia (bukan didefault ke 0) -- supaya XGBoost tahu bedanya "tidak hujan" vs
    # "tidak diketahui", dan supaya tidak diam-diam mengarang label untuk 2021-2024.
    prcp = merged["weather_prcp"]
    tmax = merged["weather_tmax"]
    merged["is_hujan"] = np.where(prcp.isna(), np.nan, (prcp > WEATHER_HUJAN_PRCP_MM).astype(float))
    merged["is_panas"] = np.where(tmax.isna(), np.nan, (tmax >= WEATHER_PANAS_TMAX_C).astype(float))

    merged = merged.drop(columns=["_tanggal_join"])

    weather_cols = list(_RAW_TO_FEATURE.values()) + ["is_hujan", "is_panas"]
    n_total = len(merged)
    n_tersedia = int(merged["weather_prcp"].notna().sum())
    log_fn(f"[WEATHER MERGE] {n_tersedia:,}/{n_total:,} baris ({n_tersedia/n_total*100:.1f}%) "
           f"punya data cuaca historis nyata (sisanya NaN, bukan dikarang). "
           f"Kolom cuaca ditambahkan: {weather_cols}")
    return merged


def add_weather_features(df: pd.DataFrame, weather_dir: str | Path = None,
                          timestamp_col: str = "timestamp", log_fn=print) -> pd.DataFrame:
    """Shortcut: load_weather_history() + merge_daily_weather_to_hourly() dalam satu panggilan."""
    weather_daily = load_weather_history(weather_dir=weather_dir, log_fn=log_fn)
    return merge_daily_weather_to_hourly(df, weather_daily, timestamp_col=timestamp_col, log_fn=log_fn)
