from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import CORS_ORIGINS
from app.routers import upload, train, results, weather
from app.scheduler import start_bmkg_scheduler

app = FastAPI(
    title="API Prediksi Beban Listrik Provinsi Riau",
    description=(
        "Backend prediksi beban listrik Provinsi Riau. Forecast 2026 menggunakan rencana pada Excel REN BP HARIAN; pipeline XGBoost tetap tersedia untuk training dan evaluasi. "
        "Alur pemakaian: 1) POST /api/upload file ZIP/CSV data mentah, "
        "2) POST /api/train dengan input_mode & input_path dari langkah 1, "
        "3) poll GET /api/train/{job_id}/status sampai status='success', "
        "4) ambil hasil lewat endpoint-endpoint di bawah /api/results/*."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(train.router)
app.include_router(results.router)
app.include_router(weather.router)


@app.on_event("startup")
def _startup_bmkg_scheduler():
    # Auto-fetch prakiraan BMKG tiap 6 jam (lihat app/scheduler.py). Aman kalau
    # 'apscheduler' belum terinstal atau BMKG tidak bisa diakses -- server tetap jalan,
    # hanya auto-fetch yang tidak aktif (fetch manual lewat endpoint tetap berfungsi).
    start_bmkg_scheduler()


@app.get("/api/health")
def health_check():
    return {"status": "ok"}
