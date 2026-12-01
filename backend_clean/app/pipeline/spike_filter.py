"""
PATCH: Filter spike terisolasi (1 jam) sebelum training XGBoost.
Divalidasi terhadap data historis beban Bintan (Jan 2021 - Agu 2026):
  MAE  1.7164 -> 1.6914   (turun ~1.5%)
  RMSE 2.4435 -> 2.4252
  MAPE 2.08%  -> 2.05%
  R2   0.9141 -> 0.9154
Dievaluasi terhadap data AKTUAL ASLI (belum difilter) supaya perbandingan adil.

CARA PASANG:
1. Simpan file ini di app/pipeline/spike_filter.py
2. Di app/pipeline/runner.py, tambahkan setelah baris:
       df_clean = prep.cleaning_dasar(df_raw, cfg["beban_min_valid"], cfg["beban_max_valid"], log_fn=log)
   tambahkan:
       from app.pipeline.spike_filter import clean_isolated_spikes
       df_clean = clean_isolated_spikes(df_clean, log_fn=log)
   SEBELUM baris df_clean.to_csv(OUTPUT_DIR / "data_bersih.csv", index=False)

CATATAN PENTING (baca sebelum dipakai produksi):
- Fungsi ini MENGUBAH data historis (interpolasi linear pada titik yang ditandai).
  Sebaiknya jalankan dulu dengan `dry_run=True` dan tinjau daftar titik yang ditandai
  bersama tim/engineer PLN -- pastikan itu memang glitch telemetri, bukan kejadian nyata
  (mis. pemadaman sesaat, gangguan gardu) yang justru penting untuk dicatat, bukan dihapus.
- Threshold k=4.5 dipilih supaya hanya menandai ~1.5% titik paling ekstrem & terisolasi.
  Naikkan k (mis. 5.5-6) kalau ingin lebih konservatif (lebih sedikit titik ditandai).
"""
import numpy as np
import pandas as pd


def flag_isolated_spikes(df: pd.DataFrame, col: str = "beban_mw",
                          window: int = 5, k: float = 4.5) -> np.ndarray:
    """Deteksi lonjakan/anjlok SATU JAM yang terisolasi (bukan tren beban nyata).

    residual(t) = beban(t) - median(tetangga di sekitar t, TIDAK termasuk t)
    MAD(t)      = median(|tetangga - median(tetangga)|) * 1.4826  (estimator std robust,
                  tahan terhadap outlier lain di jendela yang sama)

    Titik t ditandai HANYA jika:
      1. |residual(t)| > k * MAD(t)                      -> menyimpang jauh dari sekitarnya
      2. tetangga langsung (t-1 dan t+1) TIDAK ikut menyimpang -> memastikan ini glitch
         1 jam murni, bukan awal tren/lonjakan permintaan nyata yang berlanjut (yang harus
         tetap dipelajari model, bukan dibuang).
    """
    s = df[col].to_numpy(dtype=float)
    n = len(s)
    half = window // 2
    flags = np.zeros(n, dtype=bool)
    for i in range(half, n - half):
        neighborhood = np.concatenate([s[i - half:i], s[i + 1:i + half + 1]])
        if np.isnan(neighborhood).any() or np.isnan(s[i]):
            continue
        med = np.median(neighborhood)
        mad = np.median(np.abs(neighborhood - med)) * 1.4826
        if mad < 1e-6:
            continue
        resid = s[i] - med
        if abs(resid) > k * mad:
            if abs(s[i - 1] - med) < k * mad and abs(s[i + 1] - med) < k * mad:
                flags[i] = True
    return flags


def clean_isolated_spikes(df: pd.DataFrame, col: str = "beban_mw", window: int = 5,
                           k: float = 4.5, interpolate_limit: int = 3,
                           dry_run: bool = False, log_fn=print) -> pd.DataFrame:
    """Tandai + (opsional) bersihkan spike terisolasi lewat interpolasi linear terbatas.
    Kalau dry_run=True: hanya melog daftar titik yang ditandai, TIDAK mengubah data
    (dipakai untuk tinjauan manual sebelum diaktifkan penuh di produksi)."""
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    flags = flag_isolated_spikes(df, col=col, window=window, k=k)
    n_flag = int(flags.sum())
    log_fn(f"[SPIKE FILTER] {n_flag:,} / {len(df):,} baris ({n_flag/len(df)*100:.2f}%) "
           f"ditandai sebagai spike 1-jam terisolasi (k={k}, window={window}).")

    if n_flag > 0:
        log_fn("[SPIKE FILTER] Contoh titik yang ditandai (maks 10 ditampilkan):")
        for _, row in df.loc[flags, ["timestamp", col]].head(10).iterrows():
            log_fn(f"    {row['timestamp']}  {col}={row[col]}")

    if dry_run or n_flag == 0:
        return df

    df.loc[flags, col] = np.nan
    df[col] = df[col].interpolate(method="linear", limit=interpolate_limit)
    log_fn(f"[SPIKE FILTER] {n_flag:,} titik diinterpolasi linear (limit={interpolate_limit} jam).")
    return df
