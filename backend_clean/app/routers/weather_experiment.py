"""Endpoint EKSPERIMEN fitur cuaca historis (baru, ADITIF).

Router ini prefix-nya "/api/weather-experiment" -- terpisah total dari
"/api/weather" (app/routers/weather.py, lapisan koefisien BMKG) dan dari
"/api/train" (app/routers/train.py, pipeline produksi). Tidak mengubah/
menghapus endpoint yang sudah ada di router manapun.
"""
import shutil
import threading
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import WEATHER_EXPERIMENT_DIR, WEATHER_HISTORICAL_DIR
from app.jobs import job_store
from app.pipeline import weather_experiment as wxexp
from app.pipeline import weather_features as wxf

router = APIRouter(prefix="/api/weather-experiment", tags=["weather-experiment"])


class RunExperimentRequest(BaseModel):
    beban_csv_path: str | None = Field(
        None,
        description=(
            "Opsional. Path CSV beban MENTAH (kolom timestamp,beban_mw) untuk dibersihkan ulang. "
            "Kalau tidak diisi, memakai storage/output/data_bersih.csv yang sudah dihasilkan "
            "pipeline lama (POST /api/train) sebelumnya."
        ),
    )
    test_size_days: int | None = None
    max_lag: int | None = None
    max_gap_interpolasi_jam: int | None = None
    random_state: int | None = None
    n_estimators_max: int | None = None


@router.post("/upload-weather-csv")
async def upload_weather_csv(file: UploadFile = File(...)):
    """Unggah CSV cuaca historis NYATA (mis. CUACA_2025.csv, kolom wajib:
    date,tavg,tmin,tmax,prcp,wspd,pres,tsun) ke storage/weather_historis/.
    Bisa dipanggil berkali-kali untuk tahun berbeda (mis. CUACA_2026.csv nanti) --
    file lama dengan nama sama akan ditimpa, file lain TIDAK terpengaruh.
    Data cuaca yang diunggah harus data nyata -- endpoint ini tidak memvalidasi
    keaslian isi, hanya struktur kolom (divalidasi saat eksperimen dijalankan).
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix != ".csv":
        raise HTTPException(400, "Hanya file .csv yang didukung untuk cuaca historis.")

    dest_path = WEATHER_HISTORICAL_DIR / file.filename
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        preview = wxf.read_weather_csv(str(dest_path), log_fn=lambda m: None)
    except ValueError as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(400, str(e))

    return {
        "filename": file.filename,
        "saved_path": str(dest_path),
        "n_hari": len(preview),
        "tanggal_mulai": str(preview["tanggal"].min()),
        "tanggal_akhir": str(preview["tanggal"].max()),
    }


@router.get("/weather-files")
def list_weather_files():
    """Daftar file CSV cuaca historis yang sudah tersedia di storage/weather_historis/."""
    files = sorted(p.name for p in WEATHER_HISTORICAL_DIR.glob("*.csv"))
    return {"weather_dir": str(WEATHER_HISTORICAL_DIR), "files": files}


@router.post("/run")
def start_weather_experiment(req: RunExperimentRequest):
    """Jalankan eksperimen perbandingan MODEL LAMA vs MODEL + CUACA 2025 di background thread.
    Sama sekali TIDAK memicu ulang pipeline produksi (POST /api/train) ataupun mengganti
    model produksi -- lihat app/pipeline/weather_experiment.py."""
    if not any(WEATHER_HISTORICAL_DIR.glob("*.csv")):
        raise HTTPException(
            400,
            f"Belum ada file cuaca historis di '{WEATHER_HISTORICAL_DIR}'. "
            f"Unggah dulu lewat POST /api/weather-experiment/upload-weather-csv.",
        )

    job = job_store.create()
    overrides = {k: v for k, v in req.model_dump().items()
                 if k not in ("beban_csv_path",) and v is not None}

    thread = threading.Thread(
        target=wxexp.run_weather_experiment,
        kwargs=dict(job=job, beban_csv_path=req.beban_csv_path, config_overrides=overrides),
        daemon=True,
    )
    thread.start()
    return {"job_id": job.id, "status": job.status}


@router.get("/{job_id}/status")
def get_experiment_status(job_id: str, logs: bool = False):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Job tidak ditemukan.")
    return job.to_dict(include_logs=logs)


@router.get("/latest")
def get_latest_experiment_result():
    """Hasil eksperimen terakhir yang tersimpan (tidak perlu job_id -- baca langsung dari
    storage/output/weather_experiment/ringkasan_eksperimen.json)."""
    summary_path = WEATHER_EXPERIMENT_DIR / "ringkasan_eksperimen.json"
    if not summary_path.exists():
        raise HTTPException(
            404, "Belum ada hasil eksperimen. Jalankan POST /api/weather-experiment/run dulu.",
        )
    import json
    with open(summary_path) as f:
        return json.load(f)
