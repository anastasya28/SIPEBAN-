"""
CLEANING DASAR -> SORT TIMESTAMP -> TIME-BASED SPLIT -> HANDLE MISSING VALUE.
Diporting apa adanya dari notebook cell 9, 11, 13, 15 (termasuk perbaikan leakage-guard
pada interpolasi arah "forward" untuk TEST / histori dasar recursive forecasting).
"""
import numpy as np
import pandas as pd

from app.config import TARGET, TARGET_ASLI


def cleaning_dasar(df: pd.DataFrame, beban_min_valid: float, beban_max_valid: float, log_fn=print) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["beban_mw"] = pd.to_numeric(df["beban_mw"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"], keep="first")
    df = df[(df["beban_mw"] > beban_min_valid) & (df["beban_mw"] < beban_max_valid)]
    df = df[["timestamp", "beban_mw"]].reset_index(drop=True)

    log_fn(f"[CLEANING DASAR] {before:,} -> {len(df):,} baris (duplikat & nilai tidak wajar dibuang)")
    return df


def sort_timestamp(df: pd.DataFrame, log_fn=print) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    full_idx = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    df = df.set_index("timestamp").reindex(full_idx)
    df.index.name = "timestamp"
    df = df.reset_index()

    # ground truth ASLI, sebelum imputasi apa pun -> satu-satunya rujukan untuk evaluasi.
    df[TARGET_ASLI] = df[TARGET]

    log_fn(f"[SORT TIMESTAMP] Rentang {df['timestamp'].min()} s.d. {df['timestamp'].max()} | "
           f"{len(df):,} jam, {df['beban_mw'].isna().sum():,} jam kosong "
           f"({df['beban_mw'].isna().mean()*100:.2f}%)")
    return df


def _panjang_blok_nan(series: pd.Series) -> pd.Series:
    is_na = series.isna()
    blok_id = (is_na != is_na.shift()).cumsum()
    panjang = is_na.groupby(blok_id).transform("size")
    return panjang.where(is_na, 0)


def time_based_split(df: pd.DataFrame, test_size_days: int, log_fn=print):
    cutoff = df["timestamp"].max() - pd.Timedelta(days=test_size_days)
    train_raw = df[df["timestamp"] < cutoff].copy().reset_index(drop=True)
    test_raw = df[df["timestamp"] >= cutoff].copy().reset_index(drop=True)
    log_fn(f"[TIME-BASED SPLIT] Cutoff = {cutoff} | Train={len(train_raw):,} jam, Test={len(test_raw):,} jam")
    return train_raw, test_raw


def interpolate_gap_terbatas(df: pd.DataFrame, kolom: str, max_gap: int, direction: str = "both",
                              log_fn=print) -> pd.DataFrame:
    """Interpolasi HANYA blok NaN berturut-turut dengan panjang <= max_gap jam.
    direction="forward" (TEST/histori dasar forecast) memakai ffill MURNI supaya tidak
    pernah mengintip nilai masa depan (leakage-guard)."""
    df = df.copy()
    asli = df[kolom]
    panjang_gap = _panjang_blok_nan(asli)

    mask_gap_pendek = (panjang_gap > 0) & (panjang_gap <= max_gap)
    n_pendek = int(mask_gap_pendek.sum())
    n_panjang = int((panjang_gap > max_gap).sum())

    if direction == "both":
        hasil_interp = asli.interpolate(method="linear", limit_direction="both")
    else:
        hasil_interp = asli.ffill()
    hasil = asli.copy()
    hasil.loc[mask_gap_pendek] = hasil_interp.loc[mask_gap_pendek]
    df[kolom] = hasil

    log_fn(f"[IMPUTASI TERBATAS] '{kolom}': gap pendek (<= {max_gap} jam) diimputasi = "
           f"{n_pendek:,} baris | gap panjang (> {max_gap} jam) DIBIARKAN NaN = {n_panjang:,} baris")
    return df


def handle_missing_value(df: pd.DataFrame, seed_tail: pd.DataFrame = None, allow_backward: bool = True,
                          max_gap: int = 24, log_fn=print) -> pd.DataFrame:
    df = df.copy()
    combo = pd.concat([seed_tail[["timestamp", TARGET]], df], ignore_index=True) if seed_tail is not None else df
    direction = "both" if allow_backward else "forward"
    combo = interpolate_gap_terbatas(combo, TARGET, max_gap=max_gap, direction=direction, log_fn=log_fn)
    if seed_tail is not None:
        combo = combo.iloc[len(seed_tail):].reset_index(drop=True)
    sisa_nan = int(combo[TARGET].isna().sum())
    if sisa_nan:
        log_fn(f"[HANDLE MISSING VALUE] Sisa NaN pada '{TARGET}' (gap panjang, sengaja tidak diisi): {sisa_nan:,}")
    return combo


def ensure_no_nan(df: pd.DataFrame, label: str, max_lag: int, kolom: str = TARGET, log_fn=print) -> pd.DataFrame:
    """Menjamin window seed (max_lag*2 jam terakhir) 100% bebas NaN via forward-fill terbatas,
    tanpa menyentuh histori lebih lama (agar tidak mengarang data pada gap panjang)."""
    df = df.copy()
    window = min(max_lag, len(df))
    idx_seed = df.index[-window:]
    n_nan_seed = int(df.loc[idx_seed, kolom].isna().sum())
    if n_nan_seed > 0:
        log_fn(f"[CEK NaN - {label}] {n_nan_seed} NaN pada window seed ({window} jam terakhir) "
               f"-> fallback forward-fill terbatas.")
        df.loc[idx_seed, kolom] = df.loc[idx_seed, kolom].ffill()
    n_nan_seed_sisa = int(df.loc[idx_seed, kolom].isna().sum())
    assert n_nan_seed_sisa == 0, (
        f"[CEK NaN - {label}] Window seed masih memiliki {n_nan_seed_sisa} NaN di awal window. "
        f"Pastikan minimal {window} jam terakhir data historis punya observasi di awal window."
    )
    n_nan_total = int(df[kolom].isna().sum())
    if n_nan_total > 0:
        log_fn(f"[CEK NaN - {label}] OK: window seed bebas NaN. Sisa NaN histori lama "
               f"(sengaja dibiarkan): {n_nan_total:,} dari {len(df):,} baris.")
    else:
        log_fn(f"[CEK NaN - {label}] OK, 0 NaN pada '{kolom}' ({len(df):,} baris).")
    return df
