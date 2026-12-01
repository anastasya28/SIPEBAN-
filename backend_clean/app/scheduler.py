"""
PATCH: Auto-fetch BMKG berkala, supaya /api/weather/bmkg/current selalu segar
tanpa perlu klik manual "Tarik Prakiraan BMKG" tiap beberapa jam.

CARA PASANG:
1. Simpan file ini di app/scheduler.py
2. Tambahkan APScheduler ke requirements: pip install apscheduler --break-system-packages
3. Di app/main.py, tambahkan saat startup:

    from app.scheduler import start_bmkg_scheduler

    @app.on_event("startup")
    def _startup():
        start_bmkg_scheduler()

CATATAN:
- BMKG API resmi memberi prakiraan ~3 hari ke depan, diperbarui beberapa kali sehari
  -> fetch tiap 6 jam sudah lebih dari cukup, tidak perlu lebih sering.
- Kalau fetch gagal (network/API down), scheduler TIDAK menimpa data lama yang
  masih valid (weather_blocks_current.json tetap dipakai sampai fetch berikutnya
  berhasil) -- lihat app/pipeline/weather.py:fetch_bmkg_forecast, error dilempar
  apa adanya, tidak mengarang data.
"""
import logging

from app.pipeline import weather as wx

logger = logging.getLogger("app.scheduler")

_scheduler = None


def _job_fetch_bmkg():
    try:
        raw = wx.fetch_bmkg_forecast()
        blocks = wx.map_bmkg_response_to_blocks(raw)
        wx.save_manual_weather_ingest(blocks, sumber="bmkg-auto")
        logger.info(f"[SCHEDULER] Prakiraan BMKG diperbarui otomatis: {blocks}")
    except Exception as e:
        # Sengaja tidak melempar ulang exception -- kegagalan 1 kali fetch tidak boleh
        # mematikan scheduler; job berikutnya (6 jam lagi) akan coba lagi.
        logger.warning(f"[SCHEDULER] Gagal fetch BMKG otomatis: {type(e).__name__}: {e}. "
                        f"Data cuaca lama (kalau ada) tetap dipakai sampai fetch berikutnya berhasil.")


def start_bmkg_scheduler():
    """Aman dipanggil kapan pun -- kalau paket 'apscheduler' belum terinstal atau
    gagal start karena sebab lain, HANYA melog peringatan (endpoint /api/weather/*
    tetap bisa dipakai manual seperti biasa), tidak menjatuhkan seluruh aplikasi FastAPI."""
    global _scheduler
    if _scheduler is not None:
        return _scheduler
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
    except ImportError:
        logger.warning(
            "[SCHEDULER] Paket 'apscheduler' belum terinstal (lihat requirements.txt) -- "
            "auto-fetch BMKG tidak aktif. Endpoint POST /api/weather/bmkg/fetch tetap bisa "
            "dipanggil manual/lewat cron eksternal."
        )
        return None
    try:
        _scheduler = BackgroundScheduler(timezone="Asia/Jakarta")
        _scheduler.add_job(_job_fetch_bmkg, "interval", hours=6, id="bmkg_auto_fetch")
        _scheduler.add_job(_job_fetch_bmkg, "date")  # trigger sekali segera saat startup
        _scheduler.start()
        logger.info("[SCHEDULER] Auto-fetch BMKG aktif (tiap 6 jam).")
    except Exception as e:
        logger.warning(f"[SCHEDULER] Gagal start scheduler: {type(e).__name__}: {e}. "
                        f"Auto-fetch BMKG tidak aktif, endpoint manual tetap berfungsi.")
        _scheduler = None
    return _scheduler
