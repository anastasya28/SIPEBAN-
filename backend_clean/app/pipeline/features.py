"""FEATURE ENGINEERING V3: fitur kalender + lag/rolling + perubahan relatif + quantile. Diporting dari notebook cell 17,
lalu dioptimalkan untuk menaikkan R2 & menurunkan error ekstrem:
- Fitur kalender baru: jarak_ke_libur (hari ke hari libur terdekat, signed, menangkap efek
  ramp-up/ramp-down beban di sekitar hari libur panjang), is_ramadan (pola beban di Indonesia
  berubah signifikan selama bulan puasa), serta hari_ke_tahun + doy_sin/doy_cos (musiman
  tahunan yang lebih halus daripada bulan_sin/cos saja).
- Fitur lag/rolling baru: rolling MEDIAN (lebih tahan terhadap lonjakan/anomali satu-jam
  dibanding mean) dan EWM (exponentially weighted mean, lebih reaktif terhadap tren
  jangka-pendek terbaru) -- keduanya tetap dihitung di atas TARGET yang sudah di-shift(1),
  jadi tidak ada leakage waktu.
Semua fitur baru bersifat deterministik terhadap timestamp atau memakai basis shift(1),
sehingga aman dipakai identik di train, test, dan forecast rekursif (forecast.py).
"""
import numpy as np
import pandas as pd

from app.config import TARGET

try:
    import holidays
    # Rentang tahun yang lebar (bukan cuma tahun data) supaya forecast tahun depan (mis. 2026)
    # tetap mendapat fitur hari-libur yang benar, bukan fallback nol.
    ID_HOLIDAYS = holidays.Indonesia(years=range(2015, 2036))
except ImportError:
    ID_HOLIDAYS = None

# SKB 3 Menteri 2026 menjadi sumber utama untuk tahun forecast. Library
# kalender memakai tanggal perkiraan untuk beberapa hari raya dan belum
# memuat cuti bersama, sehingga tanggal resmi harus mengalahkan fallback itu.
_SKB_2026_SPECIAL_DAYS = {
    "2026-01-01": ("Libur Nasional", "Tahun Baru 2026 Masehi"),
    "2026-01-16": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2026-02-16": ("Cuti Bersama", "Cuti Bersama Imlek"),
    "2026-02-17": ("Libur Nasional", "Tahun Baru Imlek 2577 Kongzili"),
    "2026-03-18": ("Cuti Bersama", "Cuti Bersama Nyepi"),
    "2026-03-19": ("Libur Nasional", "Hari Suci Nyepi Saka 1948"),
    "2026-03-20": ("Cuti Bersama", "Cuti Bersama Idul Fitri 1447 H"),
    "2026-03-21": ("Libur Nasional", "Idul Fitri 1447 H"),
    "2026-03-22": ("Libur Nasional", "Idul Fitri 1447 H Hari Kedua"),
    "2026-03-23": ("Cuti Bersama", "Cuti Bersama Idul Fitri 1447 H"),
    "2026-03-24": ("Cuti Bersama", "Cuti Bersama Idul Fitri 1447 H"),
    "2026-04-03": ("Libur Nasional", "Wafat Yesus Kristus"),
    "2026-04-05": ("Libur Nasional", "Paskah"),
    "2026-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2026-05-14": ("Libur Nasional", "Kenaikan Yesus Kristus"),
    "2026-05-15": ("Cuti Bersama", "Cuti Bersama Kenaikan Yesus Kristus"),
    "2026-05-27": ("Libur Nasional", "Idul Adha 1447 H"),
    "2026-05-28": ("Cuti Bersama", "Cuti Bersama Idul Adha 1447 H"),
    "2026-05-31": ("Libur Nasional", "Hari Raya Waisak 2570 BE"),
    "2026-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2026-06-16": ("Libur Nasional", "Tahun Baru Islam 1448 H"),
    "2026-08-17": ("Libur Nasional", "HUT Kemerdekaan RI ke-81"),
    "2026-08-25": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2026-12-24": ("Cuti Bersama", "Cuti Bersama Natal"),
    "2026-12-25": ("Libur Nasional", "Hari Raya Natal"),
}

_OFFICIAL_HISTORICAL_SPECIAL_DAYS = {
    "2021-01-01": ("Libur Nasional", "Tahun Baru"),
    "2021-02-12": ("Libur Nasional", "Tahun Baru Imlek 2572"),
    "2021-03-11": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2021-03-14": ("Libur Nasional", "Hari Suci Nyepi Saka 1943"),
    "2021-04-02": ("Libur Nasional", "Wafat Yesus Kristus"),
    "2021-04-04": ("Libur Nasional", "Paskah"),
    "2021-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2021-05-13": ("Libur Nasional", "Idul Fitri 1442 H / Kenaikan Isa Almasih"),
    "2021-05-14": ("Libur Nasional", "Idul Fitri 1442 H Hari Kedua"),
    "2021-05-26": ("Libur Nasional", "Hari Raya Waisak 2565 BE"),
    "2021-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2021-07-20": ("Libur Nasional", "Idul Adha 1442 H"),
    "2021-08-11": ("Libur Nasional", "Tahun Baru Islam 1443 H"),
    "2021-08-17": ("Libur Nasional", "HUT RI"),
    "2021-10-19": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2021-12-25": ("Libur Nasional", "Hari Raya Natal"),
    "2022-01-01": ("Libur Nasional", "Tahun Baru"),
    "2022-02-01": ("Libur Nasional", "Tahun Baru Imlek 2573"),
    "2022-02-28": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2022-03-03": ("Libur Nasional", "Hari Suci Nyepi Saka 1944"),
    "2022-04-15": ("Libur Nasional", "Wafat Yesus Kristus"),
    "2022-04-17": ("Libur Nasional", "Paskah"),
    "2022-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2022-05-02": ("Libur Nasional", "Idul Fitri 1443 H"),
    "2022-05-03": ("Libur Nasional", "Idul Fitri 1443 H Hari Kedua"),
    "2022-05-16": ("Libur Nasional", "Hari Raya Waisak 2566 BE"),
    "2022-05-26": ("Libur Nasional", "Kenaikan Yesus Kristus"),
    "2022-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2022-07-09": ("Libur Nasional", "Idul Adha 1443 H"),
    "2022-07-10": ("Libur Nasional", "Idul Adha 1443 H Hari Kedua"),
    "2022-07-30": ("Libur Nasional", "Tahun Baru Islam 1444 H"),
    "2022-08-17": ("Libur Nasional", "HUT RI"),
    "2022-10-08": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2022-12-25": ("Libur Nasional", "Hari Raya Natal"),
    "2023-01-01": ("Libur Nasional", "Tahun Baru"),
    "2023-01-22": ("Libur Nasional", "Tahun Baru Imlek 2574"),
    "2023-02-08": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2023-03-22": ("Libur Nasional", "Hari Suci Nyepi Saka 1945"),
    "2023-04-07": ("Libur Nasional", "Wafat Yesus Kristus"),
    "2023-04-09": ("Libur Nasional", "Paskah"),
    "2023-04-22": ("Libur Nasional", "Idul Fitri 1444 H"),
    "2023-04-23": ("Libur Nasional", "Idul Fitri 1444 H Hari Kedua"),
    "2023-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2023-05-18": ("Libur Nasional", "Kenaikan Yesus Kristus"),
    "2023-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2023-06-04": ("Libur Nasional", "Hari Raya Waisak 2567 BE"),
    "2023-06-29": ("Libur Nasional", "Idul Adha 1444 H"),
    "2023-07-19": ("Libur Nasional", "Tahun Baru Islam 1445 H"),
    "2023-08-17": ("Libur Nasional", "HUT RI"),
    "2023-09-28": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2023-12-25": ("Libur Nasional", "Hari Raya Natal"),
    "2024-01-01": ("Libur Nasional", "Tahun Baru"),
    "2024-02-08": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2024-02-10": ("Libur Nasional", "Tahun Baru Imlek 2575"),
    "2024-03-11": ("Libur Nasional", "Hari Suci Nyepi Saka 1946"),
    "2024-03-29": ("Libur Nasional", "Wafat Isa Almasih"),
    "2024-03-31": ("Libur Nasional", "Paskah"),
    "2024-04-10": ("Libur Nasional", "Idul Fitri 1445 H"),
    "2024-04-11": ("Libur Nasional", "Idul Fitri 1445 H Hari Kedua"),
    "2024-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2024-05-09": ("Libur Nasional", "Kenaikan Isa Almasih"),
    "2024-05-23": ("Libur Nasional", "Hari Raya Waisak 2568 BE"),
    "2024-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2024-06-17": ("Libur Nasional", "Idul Adha 1445 H"),
    "2024-07-07": ("Libur Nasional", "Tahun Baru Islam 1446 H"),
    "2024-08-17": ("Libur Nasional", "HUT RI"),
    "2024-09-16": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2024-12-25": ("Libur Nasional", "Hari Raya Natal"),
    "2025-01-01": ("Libur Nasional", "Tahun Baru"),
    "2025-01-27": ("Libur Nasional", "Isra Mikraj Nabi Muhammad SAW"),
    "2025-01-29": ("Libur Nasional", "Tahun Baru Imlek 2576"),
    "2025-03-29": ("Libur Nasional", "Hari Suci Nyepi Saka 1947"),
    "2025-03-31": ("Libur Nasional", "Idul Fitri 1446 H"),
    "2025-04-01": ("Libur Nasional", "Idul Fitri 1446 H Hari Kedua"),
    "2025-04-18": ("Libur Nasional", "Wafat Yesus Kristus"),
    "2025-04-20": ("Libur Nasional", "Paskah"),
    "2025-05-01": ("Libur Nasional", "Hari Buruh Internasional"),
    "2025-05-12": ("Libur Nasional", "Hari Raya Waisak 2569 BE"),
    "2025-05-29": ("Libur Nasional", "Kenaikan Yesus Kristus"),
    "2025-06-01": ("Libur Nasional", "Hari Lahir Pancasila"),
    "2025-06-06": ("Libur Nasional", "Idul Adha 1446 H"),
    "2025-06-27": ("Libur Nasional", "Tahun Baru Islam 1447 H"),
    "2025-08-17": ("Libur Nasional", "HUT RI"),
    "2025-09-05": ("Libur Nasional", "Maulid Nabi Muhammad SAW"),
    "2025-12-25": ("Libur Nasional", "Hari Raya Natal"),
}

_OFFICIAL_SPECIAL_DAYS = {**_OFFICIAL_HISTORICAL_SPECIAL_DAYS, **_SKB_2026_SPECIAL_DAYS}

if ID_HOLIDAYS is not None:
    for date_text, (_, holiday_name) in _OFFICIAL_SPECIAL_DAYS.items():
        ID_HOLIDAYS[pd.Timestamp(date_text).date()] = holiday_name

# Cache array tanggal libur terurut (dipakai searchsorted vectorized -- jauh lebih cepat
# daripada .apply per-baris, penting karena forecast rekursif memanggil fungsi ini ribuan kali).
_holiday_dates = set(ID_HOLIDAYS.keys()) if ID_HOLIDAYS is not None else set()
_holiday_dates.update(pd.Timestamp(value).date() for value in _OFFICIAL_SPECIAL_DAYS)
_HOLIDAY_DATES = np.array(sorted(_holiday_dates), dtype="datetime64[D]") if _holiday_dates else None

# Rentang Ramadan (awal-akhir, hasil rukyat/hisab resmi Kemenag RI) untuk tahun-tahun yang
# tercakup data historis + tahun forecast default (2026). Beban listrik di Indonesia punya
# pola harian yang bergeser cukup jelas selama bulan puasa (mis. puncak sore/malam bergeser).
_RAMADAN_RANGES = [
    (2021, 4, 13, 2021, 5, 12),
    (2022, 4, 3, 2022, 5, 1),
    (2023, 3, 23, 2023, 4, 20),
    (2024, 3, 12, 2024, 4, 9),
    (2025, 3, 1, 2025, 3, 29),
    (2026, 2, 19, 2026, 3, 19),
]
_RAMADAN_INTERVALS = [
    (pd.Timestamp(y1, m1, d1), pd.Timestamp(y2, m2, d2)) for (y1, m1, d1, y2, m2, d2) in _RAMADAN_RANGES
]


def _is_libur(ts: pd.Timestamp) -> int:
    if ts.strftime("%Y-%m-%d") in _OFFICIAL_SPECIAL_DAYS:
        return 1
    if ID_HOLIDAYS is not None:
        return int(ts.date() in ID_HOLIDAYS)
    return 0


def _status_hari(ts: pd.Timestamp) -> tuple[str, str]:
    """Return a user-facing day category and the national holiday name."""
    official = _OFFICIAL_SPECIAL_DAYS.get(ts.strftime("%Y-%m-%d"))
    if official:
        return official
    holiday_name = str(ID_HOLIDAYS.get(ts.date(), "")) if ID_HOLIDAYS is not None else ""
    if holiday_name:
        name_lower = holiday_name.lower()
        name_map = (
            ("new year's day", "Tahun Baru"),
            ("isra and miraj", "Isra Mikraj"),
            ("lunar new year", "Tahun Baru Imlek"),
            ("day of silence", "Hari Suci Nyepi"),
            ("eid al-fitr second day", "Hari Raya Idulfitri Hari Kedua"),
            ("eid al-fitr", "Hari Raya Idulfitri"),
            ("good friday", "Wafat Isa Almasih"),
            ("international labor day", "Hari Buruh Internasional"),
            ("buddha's birthday", "Hari Raya Waisak"),
            ("ascension day", "Kenaikan Isa Almasih"),
            ("pancasila day", "Hari Lahir Pancasila"),
            ("eid al-adha", "Hari Raya Iduladha"),
            ("islamic new year", "Tahun Baru Islam"),
            ("independence day", "Hari Kemerdekaan Republik Indonesia"),
            ("prophet's birthday", "Maulid Nabi Muhammad SAW"),
            ("christmas day", "Hari Raya Natal"),
        )
        nama_hari_besar = next((label for key, label in name_map if key in name_lower), holiday_name)
        if ts.month == 1 and ts.day == 1:
            return "Tahun Baru", nama_hari_besar
        return "Libur Nasional", nama_hari_besar
    if ts.dayofweek >= 5:
        return "Hari Libur", ""
    return "Hari Kerja", ""


def _hari_ke_libur_terdekat(ts_series: pd.Series, cap: int = 10) -> np.ndarray:
    """Jarak (hari, signed) ke hari libur terdekat: negatif = beberapa hari SEBELUM libur,
    positif = beberapa hari SESUDAH libur, 0 = hari libur itu sendiri. Dibatasi +/-cap supaya
    skala fitur wajar & tidak dominan pada periode jauh dari hari libur."""
    if _HOLIDAY_DATES is None or len(_HOLIDAY_DATES) == 0:
        return np.zeros(len(ts_series), dtype=int)
    d = ts_series.dt.normalize().values.astype("datetime64[D]")
    idx = np.searchsorted(_HOLIDAY_DATES, d)
    idx_r = np.clip(idx, 0, len(_HOLIDAY_DATES) - 1)
    idx_l = np.clip(idx - 1, 0, len(_HOLIDAY_DATES) - 1)
    diff_r = (_HOLIDAY_DATES[idx_r] - d).astype("timedelta64[D]").astype(int)
    diff_l = (d - _HOLIDAY_DATES[idx_l]).astype("timedelta64[D]").astype(int)
    nearest = np.where(diff_r <= diff_l, diff_r, -diff_l)
    return np.clip(nearest, -cap, cap)


def _is_ramadan(ts_series: pd.Series) -> np.ndarray:
    out = np.zeros(len(ts_series), dtype=int)
    tanggal = ts_series.dt.normalize()
    for start, end in _RAMADAN_INTERVALS:
        out = out | ((tanggal >= start) & (tanggal <= end)).values.astype(int)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["jam"] = df["timestamp"].dt.hour
    df["hari"] = df["timestamp"].dt.day
    df["bulan"] = df["timestamp"].dt.month
    df["tahun"] = df["timestamp"].dt.year
    df["hari_dlm_minggu"] = df["timestamp"].dt.dayofweek
    df["minggu_ke"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["hari_ke_tahun"] = df["timestamp"].dt.dayofyear
    df["is_weekend"] = (df["hari_dlm_minggu"] >= 5).astype(int)
    df["is_libur"] = df["timestamp"].apply(_is_libur)
    df["is_libur"] = np.where(df["is_weekend"] == 1, 1, df["is_libur"])
    day_status = df["timestamp"].apply(_status_hari)
    df["status_hari"] = day_status.str[0]
    df["nama_hari_besar"] = day_status.str[1]
    df["jarak_ke_libur"] = _hari_ke_libur_terdekat(df["timestamp"])
    df["is_ramadan"] = _is_ramadan(df["timestamp"])
    df["jam_sin"] = np.sin(2 * np.pi * df["jam"] / 24)
    df["jam_cos"] = np.cos(2 * np.pi * df["jam"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["hari_dlm_minggu"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["hari_dlm_minggu"] / 7)
    df["bulan_sin"] = np.sin(2 * np.pi * df["bulan"] / 12)
    df["bulan_cos"] = np.cos(2 * np.pi * df["bulan"] / 12)
    # Musiman tahunan yang lebih halus daripada bulan_sin/cos saja (resolusi harian, bukan bulanan).
    df["doy_sin"] = np.sin(2 * np.pi * df["hari_ke_tahun"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["hari_ke_tahun"] / 365.25)
    return df


# Semua lag & rolling window yang dipakai. LAGS menentukan max_lag yang dibutuhkan buffer
# (lihat config.max_lag) supaya tidak ada NaN/leakage saat feature engineering test set & forecast.
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168, 336, 720]
ROLLING_WINDOWS = [3, 6, 12, 24, 48, 72, 168]
# Span EWM (exponentially weighted mean) -- lebih reaktif terhadap tren jangka-pendek terbaru
# dibanding rolling mean biasa, berguna saat beban sedang naik/turun cepat (ramp).
EWM_SPANS = [3, 12, 24]


def add_lag_rolling_features(df: pd.DataFrame, buffer: pd.DataFrame = None) -> pd.DataFrame:
    """Lag, diff/trend, dan rolling mean/std/min/max/median + EWM.
    Semua rolling/EWM statistik dihitung di atas target yang SUDAH di-shift(1) terlebih dahulu
    (`base`), artinya nilai pada baris t hanya boleh memakai informasi sampai t-1 -> no leakage.
    """
    df = df.copy()
    combo = pd.concat([buffer, df], ignore_index=True) if buffer is not None else df

    # --- lag features ---
    for lag in LAGS:
        combo[f"lag_{lag}"] = combo[TARGET].shift(lag)

    # --- diff / trend features (dibangun dari lag yang sudah aman, bukan dari TARGET langsung) ---
    combo["diff_1"] = combo["lag_1"] - combo["lag_2"]          # perubahan jam-ke-jam terakhir
    combo["diff_24"] = combo["lag_1"] - combo["lag_24"]        # tren vs jam yang sama kemarin
    combo["diff_168"] = combo["lag_1"] - combo["lag_168"]
    combo["diff_336"] = combo["lag_1"] - combo["lag_336"]
    combo["diff_720"] = combo["lag_1"] - combo["lag_720"]      # tren vs jam yang sama minggu lalu

    # --- perubahan relatif (scale-free), aman karena hanya memakai lag historis ---
    # Membantu model membaca lonjakan/penurunan sebagai persentase, bukan hanya MW absolut.
    for ref_lag in (2, 24, 168, 336, 720):
        denom = combo[f"lag_{ref_lag}"].replace(0, np.nan)
        combo[f"pct_change_{ref_lag}"] = (combo["lag_1"] - combo[f"lag_{ref_lag}"]) / denom
        combo[f"pct_change_{ref_lag}"] = combo[f"pct_change_{ref_lag}"].clip(-2.0, 2.0)

    # --- rolling mean/std/min/max/median, basis shift(1) supaya window [t-w, t-1] saja ---
    base = combo[TARGET].shift(1)
    for w in ROLLING_WINDOWS:
        roll = base.rolling(w)
        combo[f"roll_mean_{w}"] = roll.mean()
        combo[f"roll_std_{w}"] = roll.std()
        combo[f"roll_min_{w}"] = roll.min()
        combo[f"roll_max_{w}"] = roll.max()
        combo[f"roll_median_{w}"] = roll.median()  # tahan terhadap lonjakan/anomali 1 jam
        # Rentang interkuartil memberi sinyal volatilitas yang lebih robust daripada std saja.
        combo[f"roll_q25_{w}"] = roll.quantile(0.25)
        combo[f"roll_q75_{w}"] = roll.quantile(0.75)

    # --- EWM (exponentially weighted mean), basis shift(1) juga -> no-leakage ---
    for span in EWM_SPANS:
        combo[f"ewm_{span}"] = base.ewm(span=span, adjust=False).mean()

    # tren jangka pendek vs jangka panjang (rata-rata 3 jam vs rata-rata 24 jam terakhir)
    combo["trend_short_long"] = combo["roll_mean_3"] - combo["roll_mean_24"]
    # versi EWM dari trend short/long -- lebih reaktif terhadap perubahan mendadak
    combo["trend_ewm"] = combo["ewm_3"] - combo["ewm_24"]

    if buffer is not None:
        combo = combo.iloc[len(buffer):].reset_index(drop=True)
    return combo


# --- SPIKE-AWARE FEATURES (V4, strictly causal) ---------------------------------
# Semua fitur di bawah hanya memakai lag/rolling yang sudah berasal dari t-1 atau
# lebih lama. Tidak ada target(t) yang dipakai untuk membentuk X(t).
SPIKE_LAGS = [4]

def add_spike_aware_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan sinyal ramp/acceleration yang aman (past-only)."""
    df = df.copy()
    # lag 4 dibutuhkan agar delta 3 jam benar-benar = y(t-1)-y(t-4)
    df["lag_4"] = df[TARGET].shift(4)

    # Delta 1, 2, 3 jam terakhir, semuanya berakhir pada t-1.
    df["delta_1h"] = df["lag_1"] - df["lag_2"]
    df["delta_2h"] = df["lag_1"] - df["lag_3"]
    df["delta_3h"] = df["lag_1"] - df["lag_4"]

    # Acceleration = perubahan delta; tetap hanya memakai masa lalu.
    df["accel_1h"] = df["lag_1"] - 2.0 * df["lag_2"] + df["lag_3"]
    df["accel_2h"] = df["lag_1"] - 2.0 * df["lag_3"] + df["lag_4"]

    # Konsensus musiman dari beberapa titik historis yang aman.
    seasonal_cols = ["lag_24", "lag_48", "lag_72", "lag_168"]
    df["seasonal_mean_24_168"] = df[seasonal_cols].mean(axis=1)
    df["seasonal_median_24_168"] = df[seasonal_cols].median(axis=1)
    df["lag1_vs_seasonal"] = df["lag_1"] - df["seasonal_mean_24_168"]
    df["seasonal_spread"] = df[seasonal_cols].max(axis=1) - df[seasonal_cols].min(axis=1)

    # Volatility/spike score terhadap jendela historis.
    eps = 1e-6
    df["delta1_z6"] = df["delta_1h"] / (df["roll_std_6"].abs() + eps)
    df["accel_z6"] = df["accel_1h"] / (df["roll_std_6"].abs() + eps)
    df["level_gap_roll3"] = df["lag_1"] - df["roll_mean_3"]
    df["level_gap_roll6"] = df["lag_1"] - df["roll_mean_6"]
    df["level_gap_z6"] = df["level_gap_roll6"] / (df["roll_std_6"].abs() + eps)

    # Clip hanya fitur rasio agar satu anomali historis tidak mendominasi split tree.
    for c in ["delta1_z6", "accel_z6", "level_gap_z6"]:
        df[c] = df[c].clip(-10.0, 10.0)
    return df


# --- RAMP/REGIME FEATURES V7 (strictly causal) -------------------------------
def add_ramp_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur khusus transisi beban/peak, seluruhnya hanya memakai t-1 atau lebih lama."""
    df = df.copy()
    d1 = df["delta_1h"]
    d2 = df["delta_2h"]
    d3 = df["delta_3h"]

    df["ramp_up_3h"] = np.maximum(d1, 0.0) + np.maximum(d2, 0.0) + np.maximum(d3, 0.0)
    df["ramp_down_3h"] = np.minimum(d1, 0.0) + np.minimum(d2, 0.0) + np.minimum(d3, 0.0)
    df["ramp_abs_3h"] = np.abs(d1) + np.abs(d2) + np.abs(d3)
    df["ramp_net_3h"] = d1 + d2 + d3
    df["ramp_up_6h"] = df["lag_1"] - df["lag_6"]
    df["ramp_abs_6h"] = np.abs(df["lag_1"] - df["lag_6"])
    df["accel_abs"] = np.abs(df["accel_1h"]) + 0.5 * np.abs(df["accel_2h"])

    # Volatilitas relatif terhadap level. Semua berasal dari rolling masa lalu.
    eps = 1e-6
    df["volatility_ratio_6"] = df["roll_std_6"] / (df["roll_mean_6"].abs() + eps)
    df["ramp_ratio_3"] = df["ramp_abs_3h"] / (df["lag_1"].abs() + eps)

    # Zona transisi sore: 17-19 adalah area yang pada audit V6 paling sulit.
    hour = df["jam"]
    df["is_peak"] = ((hour >= 7) & (hour <= 22)).astype(int)
    df["is_evening_transition"] = hour.isin([17, 18, 19]).astype(int)
    df["is_morning_transition"] = hour.isin([6, 7, 8]).astype(int)
    df["is_night_transition"] = hour.isin([23, 0]).astype(int)

    # Interaksi numerik yang membantu tree membedakan ramp saat peak vs non-peak.
    df["evening_ramp_abs"] = df["ramp_abs_3h"] * df["is_evening_transition"]
    df["evening_ramp_down"] = np.abs(np.minimum(df["ramp_net_3h"], 0.0)) * df["is_evening_transition"]
    df["peak_ramp_abs"] = df["ramp_abs_3h"] * df["is_peak"]
    df["peak_level_gap"] = df["level_gap_roll6"] * df["is_peak"]

    # Konsensus musiman yang diberi bobot lebih besar ke jam/hari terbaru.
    df["seasonal_mean_weighted"] = (
        0.40 * df["lag_24"] + 0.25 * df["lag_48"] +
        0.20 * df["lag_72"] + 0.15 * df["lag_168"]
    )
    df["lag1_vs_seasonal_weighted"] = df["lag_1"] - df["seasonal_mean_weighted"]

    # Regime numerik: 0 stabil, 1 ramp-up, 2 ramp-down, 3 volatile.
    df["ramp_regime"] = np.select(
        [
            df["ramp_abs_3h"] >= 15.0,
            df["ramp_net_3h"] >= 8.0,
            df["ramp_net_3h"] <= -8.0,
        ],
        [3, 1, 2], default=0,
    ).astype(int)
    return df
