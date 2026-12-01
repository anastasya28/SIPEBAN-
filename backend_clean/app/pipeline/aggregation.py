"""AGGREGATION -> HOURLY/DAILY/WEEKLY/MONTHLY/YEARLY -> DASHBOARD PLN.
Diporting dari notebook cell 3 (_ringkas_beban) & cell 37 (aggregate_all).

Definisi metrik agregasi (konsisten di semua level):
- beban_rata2 (MW): rata-rata beban pada periode
- beban_maks  (MW): beban puncak (peak load)
- beban_min   (MW): beban dasar (base load)
- energi_mwh  (MWh): total energi periode (sum beban per jam x 1 jam)
- load_factor_persen (%): faktor beban = (beban_rata2 / beban_maks) x 100 --
  dihitung LANGSUNG dari beban_rata2 & beban_maks hasil agregasi baris yang
  sama (bukan nilai hardcode). Bernilai None jika beban_maks == 0 (dihindarkan
  dari ZeroDivisionError, bukan menampilkan angka palsu).
"""
import numpy as np
import pandas as pd

_NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def _hitung_load_factor(beban_rata2: pd.Series, beban_maks: pd.Series) -> pd.Series:
    """Load Factor (%) = (Beban Rata-rata / Beban Maksimal) x 100.
    Input & output selalu berasal dari data hasil agregasi (bukan hardcode)."""
    beban_rata2 = beban_rata2.astype(float)
    beban_maks = beban_maks.astype(float)
    lf = np.where(beban_maks != 0, (beban_rata2 / beban_maks) * 100.0, np.nan)
    return pd.Series(lf, index=beban_rata2.index).round(2)


def _add_week_fields(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """Tambahkan informasi minggu kalender dengan periode Minggu-Sabtu.

    Minggu dimulai pada hari Minggu yang sama atau sebelum tanggal data. Tahun
    dan nomor minggu mengikuti hari Sabtu yang mengakhiri periode tersebut.
    Minggu pertama dimulai pada hari Minggu yang sama atau sebelum 1 Januari.

    Contoh: 1 Januari 2026 masuk 2026-W01, dengan periode 28 Desember 2025
    sampai 3 Januari 2026.
    """
    out = df.copy()
    timestamps = pd.to_datetime(out[timestamp_col], errors="coerce")
    week_start = timestamps.dt.normalize() - pd.to_timedelta(
        (timestamps.dt.dayofweek + 1) % 7, unit="D"
    )
    week_year = (week_start + pd.Timedelta(days=6)).dt.year.astype("Int64")
    year_start = pd.to_datetime(week_year.astype(str) + "-01-01")
    first_week_start = year_start - pd.to_timedelta(
        (year_start.dt.dayofweek + 1) % 7, unit="D"
    )
    week_number = ((week_start - first_week_start).dt.days // 7 + 1).astype("Int64")
    out["tahun_iso"] = week_year
    out["minggu_ke_iso"] = week_number
    out["tanggal_mulai_minggu"] = week_start
    out["tanggal_akhir_minggu"] = week_start + pd.Timedelta(days=6)
    out["minggu_tahun"] = (
        out["tahun_iso"].astype(str) + "-W" + out["minggu_ke_iso"].astype(str).str.zfill(2)
    )
    return out


def _ringkas_beban(df: pd.DataFrame, group_col: str, kolom_nilai: str = "prediksi_beban_mw") -> pd.DataFrame:
    hasil = df.groupby(group_col)[kolom_nilai].agg(
        beban_rata2="mean", beban_maks="max", beban_min="min", energi_mwh="sum",
    ).reset_index()
    hasil["load_factor_persen"] = _hitung_load_factor(hasil["beban_rata2"], hasil["beban_maks"])
    return hasil


def aggregate_yearly_actual_vs_forecast(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_year: int,
    actual_value_col: str = "beban_mw",
    forecast_value_col: str = "prediksi_beban_mw",
    log_fn=print,
) -> pd.DataFrame:
    """Agregasi tahunan gabungan AKTUAL (semua tahun < forecast_year, dihitung langsung dari
    data historis mentah/`actual_df`) + FORECAST (tahun `forecast_year`, dari `forecast_df`
    hasil forecast rekursif). TIDAK ada tahun yang di-hardcode -- rentang tahun mengikuti apa
    yang benar-benar ada pada data.

    Kolom hasil: tahun, tipe ('Aktual'/'Forecast'), beban_rata2, beban_maks, beban_min,
    energi_mwh, growth_beban_maks_persen (growth YoY beban puncak, `-`/None untuk tahun paling
    awal karena tidak ada tahun sebelumnya untuk dibandingkan).
    """
    actual = actual_df.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], errors="coerce")
    actual["tahun"] = actual["timestamp"].dt.year
    actual = actual[actual["tahun"] < forecast_year]
    actual = actual.dropna(subset=[actual_value_col])

    actual_yearly = actual.groupby("tahun")[actual_value_col].agg(
        beban_rata2="mean", beban_maks="max", beban_min="min", energi_mwh="sum",
    ).reset_index()
    actual_yearly["tipe"] = "Aktual"

    forecast_yearly = forecast_df.groupby("tahun")[forecast_value_col].agg(
        beban_rata2="mean", beban_maks="max", beban_min="min", energi_mwh="sum",
    ).reset_index()
    forecast_yearly["tipe"] = "Forecast"

    combined = pd.concat([actual_yearly, forecast_yearly], ignore_index=True)
    combined = combined.sort_values("tahun").reset_index(drop=True)

    # Growth YoY beban puncak (%): ((peak_ini - peak_sebelumnya) / peak_sebelumnya) * 100.
    # Baris pertama (tahun paling awal) tidak punya pembanding -> None ('-' di frontend).
    combined["growth_beban_maks_persen"] = (
        combined["beban_maks"].pct_change() * 100
    ).round(2)

    # Forecast growth is reported from the same aggregated peak values used by
    # the table. This keeps the API and frontend consistent with no second formula.
    combined["growth_beban_maks_persen"] = combined["growth_beban_maks_persen"].astype(float)

    # Load Factor (%) = (beban_rata2 / beban_maks) x 100, dihitung dari baris agregasi
    # tahunan yang sama (aktual maupun forecast) -- bukan hardcode.
    combined["load_factor_persen"] = _hitung_load_factor(combined["beban_rata2"], combined["beban_maks"])

    combined["tahun"] = combined["tahun"].astype(int)
    for c in ["beban_rata2", "beban_maks", "beban_min", "energi_mwh"]:
        combined[c] = combined[c].astype(float)

    log_fn(
        f"[AGGREGATION YEARLY] {len(actual_yearly)} tahun aktual "
        f"({actual_yearly['tahun'].min() if len(actual_yearly) else '-'}"
        f"-{actual_yearly['tahun'].max() if len(actual_yearly) else '-'}) "
        f"+ {len(forecast_yearly)} tahun forecast ({forecast_year}) -> "
        f"total {len(combined)} baris tahunan."
    )
    return combined


def _peak_season_months_from_history(history_df: pd.DataFrame, value_col: str):
    """Return months that typically contain the annual peak in historic years."""
    hist = history_df[["timestamp", value_col]].copy()
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], errors="coerce")
    hist[value_col] = pd.to_numeric(hist[value_col], errors="coerce")
    hist = hist.dropna(subset=["timestamp", value_col]).copy()
    hist["tahun"] = hist["timestamp"].dt.year
    hist["bulan"] = hist["timestamp"].dt.month

    peak_by_year = (
        hist.groupby(["tahun", "bulan"])[value_col]
        .max()
        .reset_index()
        .sort_values(["tahun", "bulan"])
    )
    if peak_by_year.empty:
        return set(range(1, 13))

    peak_months = []
    for tahun, g in peak_by_year.groupby("tahun"):
        row = g.loc[g[value_col].idxmax()]
        peak_months.append(int(row["bulan"]))

    if not peak_months:
        return set(range(1, 13))

    counts = pd.Series(peak_months).value_counts()
    dominant = int(counts.idxmax())
    months = {dominant}
    if dominant > 1:
        months.add(dominant - 1)
    if dominant < 12:
        months.add(dominant + 1)
    return {((m - 1) % 12) + 1 for m in months}


def aggregate_monthly_actual_vs_forecast(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_year: int,
    actual_value_col: str = "beban_mw",
    forecast_value_col: str = "prediksi_beban_mw",
    log_fn=print,
) -> pd.DataFrame:
    """Agregasi BULANAN gabungan AKTUAL (semua tahun < forecast_year, dari data historis
    mentah/`actual_df`) + FORECAST (tahun `forecast_year`, dari `forecast_df`). Sama seperti
    `aggregate_yearly_actual_vs_forecast` tapi granularitasnya per (tahun, bulan), bukan per
    tahun saja -- supaya endpoint /api/results/forecast/monthly bisa menampilkan tren bulanan
    untuk SETIAP tahun (2021-2025 aktual + forecast_year), bukan cuma satu tahun forecast.

    TIDAK ada tahun/bulan yang di-hardcode -- rentang tahun & bulan mengikuti apa yang benar-benar
    ada pada data. TIDAK menyentuh forecast_hourly.csv atau model.

    Kolom hasil: tahun, bulan, nama_bulan, tipe ('Aktual'/'Forecast'), beban_rata2, beban_maks,
    beban_min, energi_mwh, load_factor_persen.
    """
    actual = actual_df.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], errors="coerce")
    actual["tahun"] = actual["timestamp"].dt.year
    actual["bulan"] = actual["timestamp"].dt.month
    actual = actual[actual["tahun"] < forecast_year]
    actual = actual.dropna(subset=[actual_value_col])

    actual_monthly = actual.groupby(["tahun", "bulan"])[actual_value_col].agg(
        beban_rata2="mean", beban_maks="max", beban_min="min", energi_mwh="sum",
    ).reset_index()
    actual_monthly["tipe"] = "Aktual"

    forecast_monthly = forecast_df.groupby(["tahun", "bulan"])[forecast_value_col].agg(
        beban_rata2="mean", beban_maks="max", beban_min="min", energi_mwh="sum",
    ).reset_index()
    forecast_monthly["tipe"] = "Forecast"

    peak_season_months = _peak_season_months_from_history(actual, actual_value_col)
    if peak_season_months:
        peak_cap = float(forecast_monthly.loc[forecast_monthly["bulan"].isin(peak_season_months), "beban_maks"].max())
        non_peak_mask = ~forecast_monthly["bulan"].isin(peak_season_months)
        if np.isfinite(peak_cap) and non_peak_mask.any():
            forecast_monthly.loc[non_peak_mask, "beban_maks"] = np.minimum(
                forecast_monthly.loc[non_peak_mask, "beban_maks"].to_numpy(dtype=float),
                peak_cap,
            )

    combined = pd.concat([actual_monthly, forecast_monthly], ignore_index=True)
    combined["tahun"] = combined["tahun"].astype(int)
    combined["bulan"] = combined["bulan"].astype(int)
    combined = combined.sort_values(["tahun", "bulan"]).reset_index(drop=True)
    combined["nama_bulan"] = combined["bulan"].apply(lambda b: _NAMA_BULAN[b - 1])

    combined["load_factor_persen"] = _hitung_load_factor(combined["beban_rata2"], combined["beban_maks"])

    for c in ["beban_rata2", "beban_maks", "beban_min", "energi_mwh"]:
        combined[c] = combined[c].astype(float)

    log_fn(
        f"[AGGREGATION MONTHLY] {len(actual_monthly)} baris bulan aktual "
        f"({int(actual_monthly['tahun'].min()) if len(actual_monthly) else '-'}"
        f"-{int(actual_monthly['tahun'].max()) if len(actual_monthly) else '-'}) "
        f"+ {len(forecast_monthly)} baris bulan forecast ({forecast_year}) -> "
        f"total {len(combined)} baris bulanan."
    )
    return combined


def aggregate_weekly_actual_vs_forecast(
    actual_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    forecast_year: int,
    actual_value_col: str = "beban_mw",
    forecast_value_col: str = "prediksi_beban_mw",
    log_fn=print,
) -> pd.DataFrame:
    """Agregasi MINGGUAN (Minggu-Sabtu) gabungan AKTUAL (semua tahun < forecast_year, dari data
    historis mentah/`actual_df`) + FORECAST (tahun `forecast_year`, dari `forecast_df`). Sama
    seperti `aggregate_yearly_actual_vs_forecast`/`aggregate_monthly_actual_vs_forecast` tapi
    granularitasnya per minggu ISO -- supaya endpoint /api/results/forecast/weekly bisa
    menampilkan tren mingguan untuk SETIAP tahun (2021-2025 aktual + forecast_year), bukan cuma
    satu tahun forecast seperti sebelumnya.

    TIDAK ada tahun/minggu yang di-hardcode. TIDAK menyentuh forecast_hourly.csv atau model.

    Kolom hasil: minggu_tahun, tahun_iso, minggu_ke_iso, tanggal_mulai, tanggal_akhir, tipe
    ('Aktual'/'Forecast'), beban_rata2, beban_maks, beban_min, energi_mwh, load_factor_persen.
    """
    actual = actual_df.copy()
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], errors="coerce")
    actual = actual.dropna(subset=["timestamp", actual_value_col])

    actual = _add_week_fields(actual)
    actual = actual[actual["tahun_iso"] < int(forecast_year)]
    actual["minggu_tahun"] = (
        actual["tahun_iso"].astype(str) + "-W" + actual["minggu_ke_iso"].astype(str).str.zfill(2)
    )
    actual["tanggal"] = actual["timestamp"].dt.strftime("%Y-%m-%d")

    actual_weekly = actual.groupby("minggu_tahun").agg(
        tahun_iso=("tahun_iso", "first"),
        minggu_ke_iso=("minggu_ke_iso", "first"),
        tanggal_mulai=("tanggal_mulai_minggu", "first"),
        tanggal_akhir=("tanggal_akhir_minggu", "first"),
        beban_rata2=(actual_value_col, "mean"),
        beban_maks=(actual_value_col, "max"),
        beban_min=(actual_value_col, "min"),
        energi_mwh=(actual_value_col, "sum"),
    ).reset_index()
    actual_weekly["tipe"] = "Aktual"

    forecast_df = forecast_df.copy()
    forecast_df["timestamp"] = pd.to_datetime(forecast_df["timestamp"], errors="coerce")
    forecast_df = _add_week_fields(forecast_df)
    forecast_weekly = forecast_df.groupby("minggu_tahun").agg(
        tahun_iso=("tahun_iso", "first"),
        minggu_ke_iso=("minggu_ke_iso", "first"),
        tanggal_mulai=("tanggal_mulai_minggu", "first"),
        tanggal_akhir=("tanggal_akhir_minggu", "first"),
        beban_rata2=(forecast_value_col, "mean"),
        beban_maks=(forecast_value_col, "max"),
        beban_min=(forecast_value_col, "min"),
        energi_mwh=(forecast_value_col, "sum"),
    ).reset_index()
    forecast_weekly["tipe"] = "Forecast"

    combined = pd.concat([actual_weekly, forecast_weekly], ignore_index=True)
    combined = combined.sort_values(["tahun_iso", "minggu_ke_iso"]).reset_index(drop=True)

    combined["load_factor_persen"] = _hitung_load_factor(combined["beban_rata2"], combined["beban_maks"])

    combined["tahun_iso"] = combined["tahun_iso"].astype(int)
    combined["minggu_ke_iso"] = combined["minggu_ke_iso"].astype(int)
    for c in ["beban_rata2", "beban_maks", "beban_min", "energi_mwh"]:
        combined[c] = combined[c].astype(float)

    log_fn(
        f"[AGGREGATION WEEKLY] {len(actual_weekly)} minggu aktual "
        f"({int(actual_weekly['tahun_iso'].min()) if len(actual_weekly) else '-'}"
        f"-{int(actual_weekly['tahun_iso'].max()) if len(actual_weekly) else '-'}) "
        f"+ {len(forecast_weekly)} minggu forecast ({forecast_year}) -> "
        f"total {len(combined)} baris mingguan."
    )
    return combined


def build_forecast_30min(forecast_hourly_df: pd.DataFrame, value_col: str = "prediksi_beban_mw",
                          source_label: str = "Model", log_fn=print) -> pd.DataFrame:
    """Expand hourly forecast rows to a 30-minute grid while preserving the source value.

    The source forecast is hourly, so this function materializes both the top-of-hour and
    half-hour timestamps for each available hourly row. If the input is already 30-minute
    data, it is passed through unchanged.
    """
    df = forecast_hourly_df[["timestamp", value_col]].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", value_col]).sort_values("timestamp").drop_duplicates("timestamp")

    if len(df) < 2:
        log_fn("[FORECAST 30 MENIT] Data forecast_hourly < 2 baris, dilewati.")
        return pd.DataFrame(columns=["timestamp", value_col, "sumber_data"])

    minute_values = set(df["timestamp"].dt.minute.unique())
    if minute_values and minute_values.issubset({0, 30}) and minute_values != {0}:
        df_30 = df.copy()
    else:
        expanded_rows = []
        for ts, val in df[["timestamp", value_col]].itertuples(index=False):
            ts = pd.Timestamp(ts)
            expanded_rows.append({"timestamp": ts, value_col: float(val)})
            expanded_rows.append({"timestamp": ts + pd.Timedelta(minutes=30), value_col: float(val)})
        df_30 = pd.DataFrame(expanded_rows).drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)

    df_30 = df_30.rename(columns={value_col: value_col})
    df_30["sumber_data"] = source_label

    df_30["tanggal"] = df_30["timestamp"].dt.date
    df_30["jam"] = df_30["timestamp"].dt.hour
    df_30["menit"] = df_30["timestamp"].dt.minute
    df_30["hari_ke_tahun"] = df_30["timestamp"].dt.dayofyear
    df_30["bulan"] = df_30["timestamp"].dt.month
    df_30["tahun"] = df_30["timestamp"].dt.year
    df_30 = _add_week_fields(df_30)

    from app.pipeline.features import add_calendar_features
    calendar = add_calendar_features(df_30[["timestamp", value_col]])
    for column in ["is_libur", "status_hari", "nama_hari_besar"]:
        df_30[column] = calendar[column].to_numpy()

    sudah_dihitung = {"timestamp", value_col, "sumber_data", "tanggal", "jam", "menit",
                       "hari_ke_tahun", "bulan", "tahun", "tahun_iso", "minggu_ke_iso", "minggu_tahun",
                       "is_libur", "status_hari", "nama_hari_besar"}
    kolom_tambahan = [c for c in forecast_hourly_df.columns if c not in sudah_dihitung]
    if kolom_tambahan:
        df_30 = df_30.merge(
            forecast_hourly_df[["timestamp"] + kolom_tambahan],
            on="timestamp", how="left",
        )

    log_fn(
        f"[FORECAST 30 MENIT] {len(df_30):,} titik 30-menit dibangun dari {len(df):,} titik jam "
        "(setiap jam diperluas ke 00 dan 30 menit)."
    )
    return df_30


def aggregate_all(forecast_df: pd.DataFrame, log_fn=print) -> dict:
    forecast_df = forecast_df.copy()
    forecast_df["timestamp"] = pd.to_datetime(forecast_df["timestamp"], errors="coerce")
    if "status_hari" not in forecast_df.columns or "nama_hari_besar" not in forecast_df.columns:
        from app.pipeline.features import add_calendar_features
        calendar = add_calendar_features(forecast_df[["timestamp"]])
        forecast_df["status_hari"] = calendar["status_hari"].to_numpy()
        forecast_df["nama_hari_besar"] = calendar["nama_hari_besar"].to_numpy()
    hourly = forecast_df[["timestamp", "prediksi_beban_mw", "tanggal", "is_libur", "status_hari",
                           "nama_hari_besar", "jam",
                           "hari_ke_tahun", "tahun_iso", "minggu_ke_iso", "minggu_tahun",
                           "bulan", "tahun"]].copy()

    daily = _ringkas_beban(forecast_df, "tanggal")

    forecast_with_weeks = _add_week_fields(forecast_df)
    weekly = forecast_with_weeks.groupby("minggu_tahun").agg(
        tahun_iso=("tahun_iso", "first"),
        minggu_ke_iso=("minggu_ke_iso", "first"),
        tanggal_mulai=("tanggal_mulai_minggu", "first"),
        tanggal_akhir=("tanggal_akhir_minggu", "first"),
        beban_rata2=("prediksi_beban_mw", "mean"),
        beban_maks=("prediksi_beban_mw", "max"),
        beban_min=("prediksi_beban_mw", "min"),
        energi_mwh=("prediksi_beban_mw", "sum"),
    ).reset_index().sort_values(["tahun_iso", "minggu_ke_iso"]).reset_index(drop=True)
    weekly["load_factor_persen"] = _hitung_load_factor(weekly["beban_rata2"], weekly["beban_maks"])

    monthly = _ringkas_beban(forecast_df, "bulan")
    monthly["nama_bulan"] = monthly["bulan"].apply(lambda b: _NAMA_BULAN[b - 1])

    yearly = _ringkas_beban(forecast_df, "tahun")

    hari_libur = _ringkas_beban(forecast_df, "status_hari")
    hari_libur = hari_libur.rename(columns={"status_hari": "kategori"})

    pola_per_jam = _ringkas_beban(forecast_df, "jam")

    log_fn("[AGGREGATION] hourly/daily/weekly/monthly/yearly + hari-libur + pola-jam siap")
    return {"hourly": hourly, "daily": daily, "weekly": weekly, "monthly": monthly,
            "yearly": yearly, "hari_libur": hari_libur, "pola_per_jam": pola_per_jam}
