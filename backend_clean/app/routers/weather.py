"""Endpoint cuaca (BMKG) untuk penyesuaian prediksi beban per jam.

Router ini murni ADITIF -- tidak mengubah/menghapus endpoint lain yang sudah
ada di app/routers/upload.py, train.py, results.py. Tidak menjalankan ulang
model XGBoost, tidak menulis ulang forecast_hourly.csv.
"""
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import BMKG_TIME_BLOCKS, OUTPUT_DIR, WEATHER_COEFFICIENTS
from app.pipeline import weather as wx

router = APIRouter(prefix="/api/weather", tags=["weather"])

logger = logging.getLogger("app.routers.weather")
logging.basicConfig(level=logging.INFO)


class HourlyWeatherItem(BaseModel):
    timestamp: str = Field(
        ..., description="Timestamp jam prediksi (ISO), harus match baris di forecast_hourly.csv, "
                          "mis. '2026-01-01T00:00:00'."
    )
    kondisi_cuaca: str = Field(
        ..., description=f"Salah satu dari: {list(WEATHER_COEFFICIENTS.keys())}"
    )


class HourlyWeatherRequest(BaseModel):
    items: list[HourlyWeatherItem] = Field(..., description="Daftar kondisi cuaca per jam dari frontend.")


class ManualWeatherIngestRequest(BaseModel):
    blocks: dict[str, str] = Field(
        ...,
        description=f"Mapping blok waktu -> kondisi cuaca. Blok valid: {list(BMKG_TIME_BLOCKS.keys())}, "
                     f"kondisi valid: {list(WEATHER_COEFFICIENTS.keys())}. "
                     "Contoh: {'01-07': 'Cerah', '08-12': 'Panas Terik', '13-17': 'Hujan', '18-24': 'Cerah'}",
    )
    sumber: str = Field("manual", description="Sumber data, mis. 'manual' atau 'bmkg'.")


@router.get("/coefficients")
def get_weather_coefficients():
    """Koefisien cuaca yang aktif saat ini. Untuk mengubah nilai, edit
    app/config.py:WEATHER_COEFFICIENTS -- tidak perlu retraining model."""
    return {"coefficients": wx.get_available_conditions()}


@router.get("/time-blocks")
def get_time_blocks():
    """Struktur 4 kelompok waktu (01-07/08-12/13-17/18-24) yang dipakai untuk
    memetakan prakiraan cuaca BMKG per jam."""
    return {"time_blocks": BMKG_TIME_BLOCKS}


@router.post("/predict-hourly")
def predict_hourly_with_weather(req: HourlyWeatherRequest):
    """Terima daftar {timestamp, kondisi_cuaca} per jam dari frontend, ambil
    prediksi_beban_mw (hasil XGBoost) yang sudah ada di forecast_hourly.csv
    untuk timestamp tsb, lalu kembalikan prediksi yang sudah disesuaikan
    dengan koefisien cuaca (prediksi_cuaca = prediksi_xgboost x koefisien).

    Tidak menjalankan ulang model, tidak menulis ulang forecast_hourly.csv.
    """
    path = OUTPUT_DIR / "forecast_hourly.csv"
    if not path.exists():
        raise HTTPException(
            404, "forecast_hourly.csv belum tersedia. Jalankan training/forecast lewat POST /api/train dulu."
        )

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.set_index("timestamp")

    hasil = []
    n_ok, n_error = 0, 0
    for item in req.items:
        try:
            ts = pd.to_datetime(item.timestamp)
        except Exception:
            hasil.append({"timestamp": item.timestamp, "kondisi_cuaca": item.kondisi_cuaca,
                          "error": "Format timestamp tidak valid."})
            n_error += 1
            continue

        if ts not in df.index:
            hasil.append({"timestamp": item.timestamp, "kondisi_cuaca": item.kondisi_cuaca,
                          "error": "Timestamp tidak ditemukan pada forecast_hourly.csv."})
            n_error += 1
            continue

        try:
            row = df.loc[ts]
            prediksi_xgb = float(row["prediksi_beban_mw"])
            hasil_item = wx.apply_weather_adjustment(prediksi_xgb, item.kondisi_cuaca)
        except ValueError as e:
            hasil.append({"timestamp": item.timestamp, "kondisi_cuaca": item.kondisi_cuaca, "error": str(e)})
            n_error += 1
            continue

        hasil_item["timestamp"] = item.timestamp
        hasil_item["blok_waktu"] = wx.get_time_block(ts.hour)
        hasil.append(hasil_item)
        n_ok += 1

    logger.info(f"[predict-hourly] {n_ok} berhasil, {n_error} gagal dari {len(req.items)} item diminta.")
    return {"total": len(req.items), "berhasil": n_ok, "gagal": n_error, "data": hasil}



class AutoHourlyWeatherRequest(BaseModel):
    timestamps: list[str] = Field(..., description="Daftar timestamp forecast yang akan otomatis memakai blok cuaca BMKG tersimpan.")


@router.post("/predict-hourly-auto")
def predict_hourly_auto_weather(req: AutoHourlyWeatherRequest):
    """Prediksi per jam + cuaca otomatis. Tidak perlu frontend mengirim kondisi per jam.

    Sumber cuaca diambil dari data BMKG terakhir yang disimpan melalui
    POST /api/weather/bmkg/fetch. Jika belum ada data BMKG, endpoint menolak
    permintaan agar sistem tidak diam-diam memakai data cuaca palsu.
    """
    path = OUTPUT_DIR / "forecast_hourly.csv"
    if not path.exists():
        raise HTTPException(404, "forecast_hourly.csv belum tersedia. Jalankan training terlebih dahulu.")

    current = wx.load_current_weather_blocks()
    if not current or not current.get("blocks"):
        raise HTTPException(409, "Data BMKG belum tersedia. Tekan 'Tarik Prakiraan BMKG' terlebih dahulu.")

    blocks = current["blocks"]
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.set_index("timestamp")

    hasil = []
    for raw_ts in req.timestamps:
        try:
            ts = pd.to_datetime(raw_ts)
            if ts not in df.index:
                raise KeyError
            prediksi_xgb = float(df.loc[ts]["prediksi_beban_mw"])
            blok = wx.get_time_block(ts.hour)
            kondisi = blocks.get(blok) if blok else None
            if not kondisi:
                kondisi = "Cerah"
            item = wx.apply_weather_adjustment(prediksi_xgb, kondisi)
            item.update({
                "timestamp": ts.isoformat(),
                "blok_waktu": blok,
                "sumber_cuaca": current.get("sumber", "bmkg"),
                "updated_at_cuaca": current.get("updated_at"),
            })
            hasil.append(item)
        except KeyError:
            hasil.append({"timestamp": raw_ts, "error": "Timestamp tidak ditemukan pada forecast_hourly.csv."})
        except Exception as e:
            hasil.append({"timestamp": raw_ts, "error": str(e)})

    return {"total": len(req.timestamps), "berhasil": sum("error" not in x for x in hasil), "data": hasil}

@router.post("/bmkg/ingest")
def ingest_bmkg_weather(req: ManualWeatherIngestRequest):
    """Simpan kondisi cuaca per blok waktu (01-07/08-12/13-17/18-24).

    Endpoint ini siap dipakai baik oleh input manual operator maupun oleh
    integrasi otomatis BMKG (lihat app/pipeline/weather.py:fetch_bmkg_forecast)
    begitu kode wilayah adm4 tersedia -- struktur data tidak perlu berubah.
    """
    try:
        payload = wx.save_manual_weather_ingest(req.blocks, sumber=req.sumber)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return payload


@router.get("/bmkg/current")
def get_current_bmkg_weather():
    """Kondisi cuaca per blok waktu yang tersimpan terakhir (hasil ingest
    manual atau BMKG)."""
    data = wx.load_current_weather_blocks()
    if data is None:
        raise HTTPException(404, "Belum ada data cuaca yang di-ingest. POST /api/weather/bmkg/ingest dulu.")
    return data


@router.post("/bmkg/fetch")
def fetch_and_ingest_bmkg_weather(adm4_code: str | None = None):
    """Panggil API resmi BMKG (adm4 default: BMKG_ADM4_CODE di app/config.py,
    yaitu Kijang Kota, Bintan Timur, Kab. Bintan) untuk lokasi PLN UP2D Riau,
    lalu simpan hasilnya ke kondisi cuaca per blok waktu (01-07/08-12/13-17/
    18-24) supaya bisa dipakai lewat GET /api/weather/bmkg/current.

    Endpoint ini melakukan panggilan jaringan keluar ke api.bmkg.go.id -- jika
    gagal (mis. tidak ada akses internet keluar dari server), mengembalikan
    502 dengan pesan error apa adanya, TIDAK mengarang data cuaca.
    """
    try:
        raw = wx.fetch_bmkg_forecast(adm4_code)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Gagal mengambil data BMKG: {type(e).__name__}: {e}")

    try:
        blocks = wx.map_bmkg_response_to_blocks(raw)
    except Exception as e:
        raise HTTPException(502, f"Gagal memetakan respons BMKG ke blok waktu: {type(e).__name__}: {e}")

    payload = wx.save_manual_weather_ingest(blocks, sumber="bmkg")
    payload["raw_lokasi"] = raw.get("lokasi") if isinstance(raw, dict) else None
    return payload
