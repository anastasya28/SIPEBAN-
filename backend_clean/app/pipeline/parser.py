"""
Parser untuk format data mentah PLN (tabel per-hari x per-jam), mendukung DUA bentuk sumber:

1. CSV mentah, mis. 'LANGGAM_BEBAN_JANUARI_2021.csv' -- satu file per bulan, resolusi per jam.
2. Excel (.xlsx/.xls) "Gabungan", mis. 'Beban_Provinsi_RIAU_2021_MW_Gabungan.xlsx' -- SATU file
   per TAHUN, berisi 12 sheet (Januari..Desember), resolusi per 30 menit (kolom '00:30'..'24:00').
   Untuk sheet Excel ini, hanya kolom jam BULAT ('01:00','02:00', ..., '24:00') yang dipakai agar
   hasilnya tetap resolusi per jam, konsisten dengan pipeline (lihat sort_timestamp/freq='h').

ZIP input boleh berisi campuran CSV (disusun per folder tahun) dan/atau Excel "Gabungan" per tahun
di root ZIP -- keduanya dibaca dan digabungkan menjadi satu DataFrame panjang (timestamp, beban_mw).

Diporting apa adanya dari notebook (cell 6 & 7), termasuk perbaikan validasi TANGGAL terhadap
jumlah hari sebenarnya di bulan tsb (calendar.monthrange) supaya tidak menggugurkan seluruh file
hanya karena baris template TANGGAL=31/29/30 yang tidak valid untuk bulan tsb.
"""
import calendar
import io
import re
import zipfile

import numpy as np
import openpyxl
import pandas as pd

_BULAN_ID = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
}
_PERIODE_PATTERN = re.compile(r"periode\s+bulan\s+([a-zA-Z]+)\s+(\d{4})", re.IGNORECASE)
_JAM_PATTERN = re.compile(r"^\d{1,2}:\d{2}$")
_TANGGAL_FULL_PATTERN = re.compile(
    r"^(\d{1,2})\s+([a-zA-Z]+)\s+(\d{4})$"
)


def _cari_periode_dari_isi(df_raw: pd.DataFrame):
    for i in range(min(15, len(df_raw))):
        for v in df_raw.iloc[i].tolist():
            if isinstance(v, str):
                m = _PERIODE_PATTERN.search(v)
                if m:
                    return m.group(1).lower(), int(m.group(2))
    return None, None


def _cari_periode_dari_nama_file(filename: str):
    fn = filename.lower()
    year_m = re.search(r"(20\d{2})", fn)
    tahun = int(year_m.group(1)) if year_m else None
    bulan_nama = next((nama for nama in _BULAN_ID if nama in fn), None)
    return bulan_nama, tahun


def parse_pln_wide_csv(file_obj, filename: str, folder_hint: str = None, verbose: bool = True,
                        log_fn=print) -> pd.DataFrame:
    """Ubah satu file CSV mentah PLN (format lebar per-hari x per-jam) menjadi
    DataFrame panjang berkolom `timestamp` (per jam) dan `beban_mw`."""
    df_raw = pd.read_csv(file_obj, header=None, dtype=str, encoding="utf-8", on_bad_lines="skip")

    bulan_dari_isi, tahun_dari_isi = _cari_periode_dari_isi(df_raw)
    bulan_dari_nama, tahun_dari_nama = _cari_periode_dari_nama_file(filename)

    if (bulan_dari_isi and bulan_dari_nama and bulan_dari_isi != bulan_dari_nama) or \
       (tahun_dari_isi and tahun_dari_nama and tahun_dari_isi != tahun_dari_nama):
        log_fn(f"[PARSER] PERINGATAN '{filename}': periode dari ISI file = "
               f"({bulan_dari_isi}, {tahun_dari_isi}) BERBEDA dengan dari NAMA file = "
               f"({bulan_dari_nama}, {tahun_dari_nama}). Memakai hasil dari ISI file.")

    bulan_nama = bulan_dari_isi or bulan_dari_nama
    tahun = tahun_dari_isi or tahun_dari_nama
    if tahun is None and folder_hint is not None:
        ym = re.search(r"(20\d{2})", str(folder_hint))
        if ym:
            tahun = int(ym.group(1))
    if bulan_nama is None or bulan_nama not in _BULAN_ID or tahun is None:
        raise ValueError(
            f"[parse_pln_wide_csv] Tidak bisa menentukan bulan/tahun untuk '{filename}'. "
            f"Pastikan ada baris 'Periode Bulan <Nama Bulan> <Tahun>' di file, atau nama "
            f"bulan+tahun ada pada nama filenya."
        )
    bulan = _BULAN_ID[bulan_nama]
    hari_maks_bulan_ini = calendar.monthrange(tahun, bulan)[1]

    header_row_idx, date_col = None, None
    for i in range(min(15, len(df_raw))):
        row = df_raw.iloc[i]
        for j, v in enumerate(row.tolist()):
            if isinstance(v, str) and v.strip().upper() == "TANGGAL":
                header_row_idx, date_col = i, j
                break
        if header_row_idx is not None:
            break
    if header_row_idx is None:
        raise ValueError(f"[parse_pln_wide_csv] Kolom 'TANGGAL' tidak ditemukan di '{filename}'.")

    header_row = df_raw.iloc[header_row_idx]
    hour_cols = []
    j = date_col + 1
    while j < len(header_row):
        v = header_row.iloc[j]
        if isinstance(v, str) and _JAM_PATTERN.match(v.strip()):
            hour_cols.append((j, v.strip()))
            j += 1
        else:
            break
    if not hour_cols:
        raise ValueError(f"[parse_pln_wide_csv] Kolom jam (mis. '1:00') tidak ditemukan di '{filename}'.")

    records = []
    baris_hari_invalid_utk_bulan = []
    r = header_row_idx + 1
    consecutive_invalid = 0
    while r < len(df_raw):
        row = df_raw.iloc[r]
        day_val = row.iloc[date_col] if date_col < len(row) else None
        try:
            hari = int(float(str(day_val).strip()))
            hari_valid_format = 1 <= hari <= 31
        except (ValueError, TypeError):
            hari_valid_format = False

        if not hari_valid_format:
            consecutive_invalid += 1
            if records or consecutive_invalid > 3:
                break
            r += 1
            continue
        consecutive_invalid = 0

        if hari > hari_maks_bulan_ini or hari < 1:
            nilai_baris = [row.iloc[c] for c, _ in hour_cols if c < len(row)]
            ada_isi = any(
                str(v).strip() not in ("", "nan", "None") for v in nilai_baris if v is not None
            )
            baris_hari_invalid_utk_bulan.append({
                "baris_ke": r, "hari_tertulis": hari, "bulan": bulan, "tahun": tahun,
                "hari_maks_bulan_ini": hari_maks_bulan_ini, "ada_isi_non_kosong": ada_isi,
            })
            if verbose and ada_isi:
                log_fn(f"[PARSER] PERHATIAN '{filename}' baris {r}: TANGGAL={hari} tidak valid "
                       f"untuk bulan {bulan}/{tahun} (maks {hari_maks_bulan_ini} hari), TAPI baris "
                       f"ini memiliki nilai non-kosong -> baris ini DILEWATI.")
            r += 1
            continue

        base = pd.Timestamp(year=tahun, month=bulan, day=hari)
        for col_idx, label_jam in hour_cols:
            if label_jam == "19:30":
                continue
            jam_ke = 24 if label_jam == "00:00" else int(label_jam.split(":")[0])
            ts = base + pd.Timedelta(hours=jam_ke)
            raw_val = row.iloc[col_idx] if col_idx < len(row) else None
            try:
                nilai = float(str(raw_val).strip())
            except (ValueError, TypeError):
                nilai = np.nan
            records.append((ts, nilai))
        r += 1

    hasil = pd.DataFrame(records, columns=["timestamp", "beban_mw"])
    n_ada_isi = sum(1 for b in baris_hari_invalid_utk_bulan if b["ada_isi_non_kosong"])
    hasil.attrs["parse_report"] = {
        "filename": filename, "bulan": bulan, "tahun": tahun,
        "hari_maks_bulan_ini": hari_maks_bulan_ini,
        "n_hari_terbaca": hasil["timestamp"].dt.date.nunique() if len(hasil) else 0,
        "n_jam_terbaca": len(hasil),
        "n_baris_hari_invalid_dilewati": len(baris_hari_invalid_utk_bulan),
        "n_baris_hari_invalid_ada_isi": n_ada_isi,
    }
    if verbose:
        log_fn(f"[PARSER] '{filename}' OK: bulan {bulan}/{tahun} ({hari_maks_bulan_ini} hari), "
               f"{hasil['timestamp'].dt.date.nunique() if len(hasil) else 0} hari x jam terbaca "
               f"= {len(hasil):,} baris")
    return hasil


def _parse_tanggal_full(nilai) -> "tuple[int, int, int] | None":
    """Uraikan sel TANGGAL berformat lengkap, mis. '01 Januari 2021' -> (hari, bulan, tahun).
    Menangani juga kasus openpyxl mengembalikan objek datetime/date langsung (kalau sel diformat
    sebagai tanggal Excel asli, bukan teks)."""
    import datetime as _dt
    if isinstance(nilai, (_dt.datetime, _dt.date)):
        return nilai.day, nilai.month, nilai.year
    if nilai is None:
        return None
    teks = str(nilai).strip()
    m = _TANGGAL_FULL_PATTERN.match(teks)
    if not m:
        return None
    hari = int(m.group(1))
    bulan_nama = m.group(2).strip().lower()
    tahun = int(m.group(3))
    bulan = _BULAN_ID.get(bulan_nama)
    if bulan is None:
        return None
    return hari, bulan, tahun


def parse_pln_wide_excel_sheet(rows: list, filename: str, sheet_name: str, tahun_hint: int = None,
                                verbose: bool = True, log_fn=print) -> pd.DataFrame:
    """Ubah satu SHEET Excel "Gabungan" (satu bulan, resolusi per 30 menit, kolom TANGGAL berisi
    tanggal lengkap mis. '01 Januari 2021') menjadi DataFrame panjang (timestamp per jam, beban_mw).

    Hanya kolom jam BULAT ('01:00', '02:00', ..., '24:00') yang diambil -- kolom ':30' (setengah
    jam) sengaja DILEWATI supaya resolusi akhir tetap per jam, konsisten dengan parser CSV lama
    dan dengan `sort_timestamp` (freq='h')."""
    bulan_dari_sheet = next(
        (nama for nama, num in _BULAN_ID.items() if nama == sheet_name.strip().lower()), None
    )
    if bulan_dari_sheet is None:
        # fallback: nama sheet mengandung nama bulan (mis. spasi/angka tambahan)
        sn = sheet_name.strip().lower()
        bulan_dari_sheet = next((nama for nama in _BULAN_ID if nama in sn), None)
    bulan = _BULAN_ID.get(bulan_dari_sheet) if bulan_dari_sheet else None

    tahun_dari_judul = None
    for i in range(min(5, len(rows))):
        for v in rows[i]:
            if isinstance(v, str):
                ym = re.search(r"(20\d{2})", v)
                if ym:
                    tahun_dari_judul = int(ym.group(1))
                    break
        if tahun_dari_judul:
            break
    tahun = tahun_dari_judul or tahun_hint
    if bulan is None or tahun is None:
        raise ValueError(
            f"[parse_pln_wide_excel_sheet] Tidak bisa menentukan bulan/tahun untuk sheet "
            f"'{sheet_name}' di '{filename}'."
        )
    hari_maks_bulan_ini = calendar.monthrange(tahun, bulan)[1]

    header_row_idx, date_col = None, None
    for i in range(min(15, len(rows))):
        row = rows[i]
        for j, v in enumerate(row):
            if isinstance(v, str) and v.strip().upper() == "TANGGAL":
                header_row_idx, date_col = i, j
                break
        if header_row_idx is not None:
            break
    if header_row_idx is None:
        raise ValueError(
            f"[parse_pln_wide_excel_sheet] Kolom 'TANGGAL' tidak ditemukan di sheet "
            f"'{sheet_name}' ('{filename}')."
        )

    header_row = rows[header_row_idx]
    jam_cols = []
    j = date_col + 1
    while j < len(header_row):
        v = header_row[j]
        if isinstance(v, str) and _JAM_PATTERN.match(v.strip()):
            jam_cols.append((j, v.strip()))
            j += 1
        else:
            break
    # hanya pakai kolom jam BULAT (mis. '01:00'), lewati kolom ':30' (setengah jam)
    hour_cols = [(c, label) for c, label in jam_cols if label.endswith(":00")]
    if not hour_cols:
        raise ValueError(
            f"[parse_pln_wide_excel_sheet] Kolom jam bulat (mis. '01:00') tidak ditemukan di "
            f"sheet '{sheet_name}' ('{filename}')."
        )

    records = []
    baris_hari_invalid_utk_bulan = []
    for r in range(header_row_idx + 1, len(rows)):
        row = rows[r]
        date_val = row[date_col] if date_col < len(row) else None
        parsed = _parse_tanggal_full(date_val)
        if parsed is None:
            continue
        hari, bulan_baris, tahun_baris = parsed
        if bulan_baris != bulan or tahun_baris != tahun:
            continue
        if hari > hari_maks_bulan_ini or hari < 1:
            nilai_baris = [row[c] if c < len(row) else None for c, _ in hour_cols]
            ada_isi = any(
                str(v).strip() not in ("", "nan", "None") for v in nilai_baris if v is not None
            )
            baris_hari_invalid_utk_bulan.append({
                "baris_ke": r, "hari_tertulis": hari, "bulan": bulan, "tahun": tahun,
                "hari_maks_bulan_ini": hari_maks_bulan_ini, "ada_isi_non_kosong": ada_isi,
            })
            continue

        base = pd.Timestamp(year=tahun, month=bulan, day=hari)
        for col_idx, label_jam in hour_cols:
            jam_ke = 24 if label_jam == "24:00" else int(label_jam.split(":")[0])
            ts = base + pd.Timedelta(hours=jam_ke)
            raw_val = row[col_idx] if col_idx < len(row) else None
            try:
                nilai = float(str(raw_val).strip())
            except (ValueError, TypeError):
                nilai = np.nan
            records.append((ts, nilai))

    hasil = pd.DataFrame(records, columns=["timestamp", "beban_mw"])
    n_ada_isi = sum(1 for b in baris_hari_invalid_utk_bulan if b["ada_isi_non_kosong"])
    hasil.attrs["parse_report"] = {
        "filename": f"{filename}::{sheet_name}", "bulan": bulan, "tahun": tahun,
        "hari_maks_bulan_ini": hari_maks_bulan_ini,
        "n_hari_terbaca": hasil["timestamp"].dt.date.nunique() if len(hasil) else 0,
        "n_jam_terbaca": len(hasil),
        "n_baris_hari_invalid_dilewati": len(baris_hari_invalid_utk_bulan),
        "n_baris_hari_invalid_ada_isi": n_ada_isi,
    }
    if verbose:
        log_fn(f"[PARSER] '{filename}::{sheet_name}' OK: bulan {bulan}/{tahun} "
               f"({hari_maks_bulan_ini} hari), "
               f"{hasil['timestamp'].dt.date.nunique() if len(hasil) else 0} hari x jam terbaca "
               f"= {len(hasil):,} baris")
    return hasil


def parse_pln_wide_excel_workbook(file_bytes: bytes, filename: str, verbose: bool = True,
                                   log_fn=print) -> pd.DataFrame:
    """Baca SATU file Excel "Gabungan" (satu tahun, 12 sheet bulan) dan gabungkan semua sheet
    menjadi satu DataFrame panjang (timestamp, beban_mw)."""
    _, tahun_dari_nama = _cari_periode_dari_nama_file(filename)
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=True)
    try:
        frames = []
        for sheet_name in wb.sheetnames:
            if sheet_name.strip().lower() not in _BULAN_ID:
                continue  # lewati sheet yang bukan nama bulan (mis. sheet ringkasan/README)
            ws = wb[sheet_name]
            rows = [list(row) for row in ws.iter_rows(values_only=True)]
            if not rows:
                continue
            try:
                df_sheet = parse_pln_wide_excel_sheet(
                    rows, filename=filename, sheet_name=sheet_name,
                    tahun_hint=tahun_dari_nama, verbose=verbose, log_fn=log_fn,
                )
            except ValueError as e:
                log_fn(f"[PARSER] GAGAL sheet '{sheet_name}' di '{filename}' -> {e}")
                continue
            frames.append(df_sheet)
        if not frames:
            raise ValueError(f"Tidak ada sheet bulan yang berhasil diurai dari '{filename}'.")
        return pd.concat(frames, ignore_index=True, sort=False)
    finally:
        wb.close()


def _baca_satu_csv_dari_zip(z: zipfile.ZipFile, name: str, folder: str, log_fn=print):
    with z.open(name) as f:
        try:
            df_try = pd.read_csv(f)
            kolom_lower = {str(c).strip().lower() for c in df_try.columns}
            if {"timestamp", "beban_mw"}.issubset(kolom_lower):
                df_try.columns = [str(c).strip().lower() for c in df_try.columns]
                df_try["timestamp"] = pd.to_datetime(df_try["timestamp"], errors="coerce")
                return df_try[["timestamp", "beban_mw"]], None
        except Exception:
            pass

    with z.open(name) as f:
        df_parsed = parse_pln_wide_csv(f, filename=name, folder_hint=folder, log_fn=log_fn)
        return df_parsed, df_parsed.attrs.get("parse_report")


def load_data_from_zip(zip_path: str, log_fn=print) -> pd.DataFrame:
    """Baca semua data mentah dari dalam ZIP dan gabungkan menjadi satu DataFrame panjang
    (timestamp, beban_mw). Mendukung dua bentuk isi ZIP (boleh campuran keduanya):

    - CSV per bulan, disusun per folder tahun (format lama).
    - Excel "Gabungan" per tahun (.xlsx/.xls), masing-masing berisi 12 sheet bulan (format baru,
      mis. 'Beban_Provinsi_RIAU_2021_MW_Gabungan.xlsx').
    """
    import os
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"File ZIP tidak ditemukan: {zip_path}")

    frames, ringkasan = [], []
    file_berhasil, file_gagal = [], []
    with zipfile.ZipFile(zip_path, "r") as z:
        all_names = [n for n in z.namelist() if not n.endswith("/")]
        csv_names = [n for n in all_names if n.lower().endswith(".csv")]
        excel_names = [n for n in all_names if n.lower().endswith((".xlsx", ".xls"))]
        data_names = csv_names + excel_names
        if not data_names:
            raise ValueError(
                f"Tidak ada file CSV maupun Excel (.xlsx/.xls) ditemukan di dalam {zip_path}"
            )

        for name in sorted(csv_names):
            folder = name.split("/")[0] if "/" in name else "(root)"
            try:
                df_part, parse_report = _baca_satu_csv_dari_zip(z, name, folder, log_fn=log_fn)
            except Exception as e:
                log_fn(f"[DATA] GAGAL '{name}' -> {type(e).__name__}: {e}")
                file_gagal.append({"file": name, "folder": folder, "error": f"{type(e).__name__}: {e}"})
                continue
            df_part = df_part.copy()
            df_part["source_file"] = name
            df_part["folder_tahun"] = folder
            frames.append(df_part)
            baris_info = {"folder": folder, "file": name, "n_baris": len(df_part)}
            if parse_report:
                baris_info["n_baris_hari_invalid_dilewati"] = parse_report.get("n_baris_hari_invalid_dilewati", 0)
                baris_info["n_baris_hari_invalid_ada_isi"] = parse_report.get("n_baris_hari_invalid_ada_isi", 0)
            ringkasan.append(baris_info)
            file_berhasil.append(name)

        for name in sorted(excel_names):
            folder = name.split("/")[0] if "/" in name else "(root)"
            try:
                file_bytes = z.read(name)
                df_part = parse_pln_wide_excel_workbook(file_bytes, filename=name, log_fn=log_fn)
            except Exception as e:
                log_fn(f"[DATA] GAGAL '{name}' -> {type(e).__name__}: {e}")
                file_gagal.append({"file": name, "folder": folder, "error": f"{type(e).__name__}: {e}"})
                continue
            df_part = df_part.copy()
            df_part["source_file"] = name
            df_part["folder_tahun"] = folder
            frames.append(df_part)
            ringkasan.append({"folder": folder, "file": name, "n_baris": len(df_part)})
            file_berhasil.append(name)

    if not frames:
        raise ValueError(f"Tidak ada CSV maupun Excel yang berhasil diurai dari {zip_path}")

    df_all = pd.concat(frames, ignore_index=True, sort=False)
    log_fn(f"[DATA] {len(file_berhasil)}/{len(data_names)} file berhasil diparse, "
           f"{len(file_gagal)} gagal, total {len(df_all):,} baris timestamp.")
    if file_gagal:
        for item in file_gagal:
            log_fn(f"        - GAGAL {item['file']}: {item['error']}")
    return df_all


def load_data(input_mode: str, input_zip_path: str = None, input_path: str = None, log_fn=print) -> pd.DataFrame:
    if input_mode == "zip":
        return load_data_from_zip(input_zip_path, log_fn=log_fn)
    df = pd.read_csv(input_path)
    log_fn(f"[DATA] Terbaca {df.shape[0]:,} baris dari {input_path}")
    return df
