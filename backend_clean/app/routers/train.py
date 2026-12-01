import threading

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.jobs import job_store
from app.pipeline.runner import run_pipeline

router = APIRouter(prefix="/api/train", tags=["train"])


class TrainRequest(BaseModel):
    input_mode: str = Field(..., description="'zip' atau 'csv', dari respons /api/upload")
    input_path: str = Field(..., description="path file hasil /api/upload")
    test_size_days: int | None = None
    max_lag: int | None = None
    max_gap_interpolasi_jam: int | None = None
    forecast_year: int | None = None
    horizons_validasi: list[int] | None = None
    horizon_origin_step_hours: int | None = None
    n_iter_search: int | None = Field(
        None, description="jumlah kandidat hyperparameter walk-forward; kecilkan (mis. 5) untuk uji cepat"
    )
    cv_splits: int | None = Field(None, description="jumlah fold TimeSeriesSplit untuk walk-forward tuning")
    early_stopping_rounds: int | None = Field(
        None, description="early stopping rounds per fold saat tuning & saat fit final"
    )
    n_estimators_max: int | None = Field(
        None, description="batas atas n_estimators sebelum early stopping menghentikan training"
    )
    objectives_to_compare: list[str] | None = Field(
        None, description="objective XGBoost yang dibandingkan, mis. ['reg:squarederror','reg:pseudohubererror']"
    )
    autogluon_enabled: bool | None = Field(
        None, description="aktifkan model pembanding/ensemble AutoGluon (default: True, lihat app/config.py)"
    )
    autogluon_time_limit: int | None = Field(
        None, description="batas waktu training AutoGluon dalam detik (default: 300)"
    )
    autogluon_presets: str | None = Field(
        None, description="preset AutoGluon: 'medium_quality' | 'good_quality' | 'high_quality' | 'best_quality'"
    )
    ag_ts_backtest_enabled: bool | None = Field(
        None, description="jalankan backtest 7 model deep learning AutoGluon TimeSeries (default: True)"
    )
    ag_ts_max_epochs: int | None = Field(
        None, description="max epoch tiap model deep learning (default: 20; kecilkan untuk uji cepat)"
    )
    ag_ts_context_length: int | None = Field(
        None, description="panjang konteks histori dalam jam untuk model deep learning (default: 336)"
    )
    ag_ts_time_limit_forecast: int | None = Field(
        None, description="batas waktu fit forecast 7 model deep learning, detik (default: 3600)"
    )
    ag_ts_time_limit_backtest: int | None = Field(
        None, description="batas waktu fit backtest 7 model deep learning, detik (default: 1800)"
    )
    lstm_enabled: bool | None = Field(
        None, description="aktifkan training/evaluasi LSTM (default: True)"
    )
    lstm_time_steps: int | None = Field(
        None, description="panjang window sequence LSTM dalam jam (default: 24)"
    )
    lstm_hidden_size: int | None = Field(
        None, description="ukuran hidden layer LSTM (default: 64)"
    )
    lstm_epochs: int | None = Field(
        None, description="jumlah epoch LSTM (default: 30)"
    )
    lstm_learning_rate: float | None = Field(
        None, description="learning rate LSTM (default: 1e-3)"
    )
    lstm_batch_size: int | None = Field(
        None, description="batch size training LSTM (default: 64)"
    )


@router.post("")
def start_training(req: TrainRequest):
    if req.input_mode not in ("zip", "csv"):
        raise HTTPException(400, "input_mode harus 'zip' atau 'csv'.")

    job = job_store.create()
    overrides = {k: v for k, v in req.model_dump().items()
                 if k not in ("input_mode", "input_path") and v is not None}

    thread = threading.Thread(
        target=run_pipeline,
        kwargs=dict(job=job, input_mode=req.input_mode, input_path=req.input_path, config_overrides=overrides),
        daemon=True,
    )
    thread.start()

    return {"job_id": job.id, "status": job.status}


@router.get("/{job_id}/status")
def get_status(job_id: str, logs: bool = False):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "Job tidak ditemukan.")
    return job.to_dict(include_logs=logs)


@router.get("/latest")
def get_latest_job():
    job = job_store.latest()
    if job is None:
        raise HTTPException(404, "Belum ada job yang dijalankan.")
    return job.to_dict()
