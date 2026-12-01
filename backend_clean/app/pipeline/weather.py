"""INTEGRASI CUACA (BMKG) UNTUK PENYESUAIAN PREDIKSI BEBAN PER JAM.

Modul ini TIDAK menyentuh model XGBoost, training, atau forecast rekursif yang
sudah ada (app/pipeline/model.py, forecast.py, runner.py tidak diubah sama
sekali oleh modul ini). Modul ini murni lapisan penyesuaian (multiplier) di
atas nilai `prediksi_beban_mw` yang sudah dihasilkan XGBoost & tersimpan di
storage/output/forecast_hourly.csv.

Rumus:
    prediksi_cuaca = prediksi_xgboost x koefisien_cuaca

Koefisien (lihat app/config.py:WEATHER_COEFFICIENTS) adalah KONFIGURASI awal,
bukan hasil kalkulasi dari data test model, dan bisa diubah kapan saja tanpa
retraining apapun.

BMKG:
API resmi BMKG -> GET https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4=<kode>
mengembalikan prakiraan per-3-jam untuk 3 hari ke depan berbasis kode wilayah
administrasi tingkat IV (adm4, mengacu Kepmendagri 100.1.1-6117/2022). Kode
adm4 default project ini adalah 21.01.06.1008 (Kelurahan Kijang Kota, Kec.
Bintan Timur, Kab. Bintan -- Kepulauan Riau), dipilih mewakili pusat
kota/ekonomi Bintan sebagai area beban PLN UP2D Riau (lihat
app/config.py:BMKG_ADM4_CODE, override lewat env var BMKG_ADM4_CODE kapan
saja kalau titik yang lebih presisi -- mis. per gardu induk -- sudah
ditentukan). Yang disediakan di sini:

  1. `get_time_block(jam)`      -- petakan jam (0-23) ke salah satu dari 4
                                    kelompok waktu (01-07/08-12/13-17/18-24).
  2. `fetch_bmkg_forecast(...)` -- pemanggil API resmi BMKG di atas, memakai
                                    BMKG_ADM4_CODE (bisa dioverride per-call).
                                    TIDAK dipanggil otomatis oleh endpoint
                                    prediksi manapun di project ini (data BMKG
                                    real-time perlu dicek/divalidasi network
                                    egress-nya dulu) -- disediakan sebagai
                                    util siap pakai lewat endpoint terpisah.
  3. `save_manual_weather_ingest()` / `load_current_weather_blocks()` --
                                    penyimpanan lokal (JSON, di
                                    storage/output/) untuk kondisi cuaca per
                                    blok waktu, supaya sistem tetap bisa
                                    dipakai (mis. operator input manual, atau
                                    hasil tarikan BMKG lewat proses terpisah)
                                    sebelum integrasi BMKG otomatis aktif --
                                    tanpa mengganggu endpoint yang sudah ada.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional

from app.config import (
    BMKG_ADM4_CODE,
    BMKG_API_BASE_URL,
    BMKG_TIME_BLOCKS,
    OUTPUT_DIR,
    WEATHER_COEFFICIENTS,
)

logger = logging.getLogger("app.pipeline.weather")

WEATHER_BLOCK_STORE_PATH = OUTPUT_DIR / "weather_blocks_current.json"


# --------------------------------------------------------------------------
# Koefisien cuaca
# --------------------------------------------------------------------------
def get_available_conditions() -> dict:
    """Kondisi cuaca yang didukung + koefisien pengali saat ini. Sumber
    tunggal kebenaran ada di app/config.py:WEATHER_COEFFICIENTS -- ubah nilai
    di sana saja, tidak perlu diubah di tempat lain."""
    return dict(WEATHER_COEFFICIENTS)


def get_coefficient(kondisi_cuaca: str) -> float:
    if kondisi_cuaca not in WEATHER_COEFFICIENTS:
        raise ValueError(
            f"Kondisi cuaca '{kondisi_cuaca}' tidak dikenal. "
            f"Pilihan valid: {list(WEATHER_COEFFICIENTS.keys())}"
        )
    return WEATHER_COEFFICIENTS[kondisi_cuaca]


def apply_weather_adjustment(prediksi_xgboost: float, kondisi_cuaca: str) -> dict:
    """prediksi_cuaca = prediksi_xgboost x koefisien_cuaca.

    Hanya menghitung nilai turunan untuk dikirim ke client -- TIDAK menulis
    ulang forecast_hourly.csv ataupun mengubah model/hasil XGBoost apapun.
    """
    koef = get_coefficient(kondisi_cuaca)
    prediksi_xgboost = float(prediksi_xgboost)
    prediksi_cuaca = prediksi_xgboost * koef
    return {
        "prediksi_beban_mw": prediksi_xgboost,
        "kondisi_cuaca": kondisi_cuaca,
        "koefisien_cuaca": koef,
        "prediksi_cuaca_mw": prediksi_cuaca,
    }


# --------------------------------------------------------------------------
# Kelompok waktu BMKG
# --------------------------------------------------------------------------
def get_time_block(jam: int) -> Optional[str]:
    """Petakan jam (0-23) ke salah satu dari 4 kelompok waktu BMKG
    (01-07/08-12/13-17/18-24). Jam 00 dianggap representasi jam ke-24
    (akhir blok malam) sehingga masuk blok '18-24'."""
    if jam == 0:
        return "18-24"
    for label, rng in BMKG_TIME_BLOCKS.items():
        if rng["start_hour"] <= jam <= rng["end_hour"]:
            return label
    return None


# --------------------------------------------------------------------------
# Integrasi BMKG resmi (siap pakai, tidak dipanggil otomatis)
# --------------------------------------------------------------------------
def fetch_bmkg_forecast(adm4_code: str | None = None) -> dict:
    """Panggil API resmi BMKG:
    GET https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4=<kode_wilayah>

    Mengembalikan prakiraan cuaca per-3-jam untuk 3 hari ke depan (format
    JSON asli BMKG). TIDAK dipanggil otomatis oleh endpoint prediksi manapun
    di project ini -- disediakan sebagai util siap pakai begitu kode wilayah
    (adm4) untuk lokasi UP2D Riau sudah dikonfirmasi & diisi lewat env var
    BMKG_ADM4_CODE (atau argumen `adm4_code`).

    Raises:
        RuntimeError jika kode wilayah belum dikonfigurasi (bukan mengembalikan
        data palsu/mengarang).
    """
    code = adm4_code or BMKG_ADM4_CODE
    if not code:
        raise RuntimeError(
            "BMKG_ADM4_CODE belum dikonfigurasi. Isi kode wilayah administrasi "
            "tingkat IV (kelurahan/desa) yang valid untuk lokasi UP2D Riau "
            "(mengacu Kepmendagri 100.1.1-6117/2022), lihat "
            "https://data.bmkg.go.id/prakiraan-cuaca/ untuk cara memperolehnya."
        )
    try:
        import requests
    except ImportError as e:
        raise RuntimeError(
            "Paket 'requests' belum terinstal di environment backend. "
            "Tambahkan 'requests' ke requirements sebelum mengaktifkan fetch BMKG."
        ) from e

    url = f"{BMKG_API_BASE_URL}?adm4={code}"
    logger.info(f"[BMKG] Fetch prakiraan cuaca: {url}")
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def _map_bmkg_condition(weather_desc: Optional[str], suhu_celsius: Optional[float]) -> str:
    """Heuristik awal memetakan deskripsi cuaca BMKG (mis. 'Hujan Ringan',
    'Cerah Berawan', 'Berawan Tebal') + suhu ke salah satu dari 3 kondisi yang
    dipakai sistem ini (Cerah/Hujan/Panas Terik). BMKG punya lebih banyak
    kategori daripada 3 kondisi di sini, jadi sebagian informasi (mis. tingkat
    keparahan hujan) disederhanakan -- ini titik yang paling mudah disesuaikan
    kalau tim ingin pemetaan yang lebih detail nantinya."""
    desc = (weather_desc or "").lower()
    if "hujan" in desc:
        return "Hujan"
    if suhu_celsius is not None and suhu_celsius >= 33:
        return "Panas Terik"
    return "Cerah"


def map_bmkg_response_to_blocks(raw_response: dict) -> dict:
    """Sederhanakan respons JSON API resmi BMKG (prakiraan per-3-jam, beberapa
    hari ke depan) menjadi kondisi cuaca per blok waktu (01-07/08-12/13-17/
    18-24) untuk HARI PERTAMA pada respons. Kalau ada beberapa slot 3-jam yang
    jatuh pada blok yang sama, dipakai slot PERTAMA yang ditemukan.

    Struktur respons BMKG bisa sedikit bervariasi antar versi endpoint; fungsi
    ini best-effort menelusuri struktur umum ('data'[0]['cuaca'] -> list-of-
    list slot 3-jam) dan melempar ValueError dengan pesan jelas kalau struktur
    tidak dikenali -- TIDAK menebak/mengarang nilai kalau parsing gagal.
    """
    try:
        entries_nested = raw_response["data"][0]["cuaca"]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(
            "Struktur respons BMKG tidak dikenali (field 'data[0].cuaca' tidak ditemukan)."
        ) from e

    flat_entries = [item for day in entries_nested for item in day]
    if not flat_entries:
        raise ValueError("Respons BMKG tidak berisi data prakiraan cuaca.")

    blocks: dict = {}
    for entry in flat_entries:
        local_dt = entry.get("local_datetime")
        if not local_dt:
            continue
        try:
            jam = datetime.fromisoformat(local_dt).hour
        except ValueError:
            continue
        blok = get_time_block(jam)
        if blok is None or blok in blocks:
            continue  # blok ini sudah terisi slot pertama yang ditemukan
        blocks[blok] = _map_bmkg_condition(entry.get("weather_desc"), entry.get("t"))

    if not blocks:
        raise ValueError("Tidak ada slot waktu BMKG yang berhasil dipetakan ke blok waktu.")
    return blocks


# --------------------------------------------------------------------------
# Penyimpanan lokal kondisi cuaca per blok waktu (manual atau hasil BMKG)
# --------------------------------------------------------------------------
def save_manual_weather_ingest(blocks: dict[str, str], sumber: str = "manual") -> dict:
    """Simpan kondisi cuaca per blok waktu (01-07/08-12/13-17/18-24).

    Dipakai sebagai fallback/default kondisi cuaca kalau frontend tidak
    mengirim kondisi_cuaca eksplisit untuk suatu jam. Sama sekali tidak
    menyentuh file output pipeline (forecast_hourly.csv, model, dst).
    """
    invalid_blocks = [b for b in blocks if b not in BMKG_TIME_BLOCKS]
    if invalid_blocks:
        raise ValueError(
            f"Blok waktu tidak dikenal: {invalid_blocks}. Valid: {list(BMKG_TIME_BLOCKS.keys())}"
        )
    invalid_cond = [c for c in blocks.values() if c not in WEATHER_COEFFICIENTS]
    if invalid_cond:
        raise ValueError(
            f"Kondisi cuaca tidak dikenal: {invalid_cond}. Valid: {list(WEATHER_COEFFICIENTS.keys())}"
        )

    payload = {
        "updated_at": datetime.now().isoformat(),
        "sumber": sumber,
        "blocks": blocks,
    }
    WEATHER_BLOCK_STORE_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    logger.info(f"[WEATHER] Kondisi cuaca per blok waktu disimpan (sumber={sumber}): {blocks}")
    return payload


def load_current_weather_blocks() -> Optional[dict]:
    """Ambil kondisi cuaca per blok waktu yang terakhir disimpan, atau None
    jika belum pernah ada data yang di-ingest."""
    if not WEATHER_BLOCK_STORE_PATH.exists():
        return None
    return json.loads(WEATHER_BLOCK_STORE_PATH.read_text())
