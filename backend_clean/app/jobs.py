"""Job store sederhana (in-memory, thread-safe) untuk melacak status pipeline yang berjalan
di background thread. Cukup untuk single-process deployment; kalau nanti perlu multi-worker,
tinggal ganti backing store ini dengan Redis/DB tanpa mengubah router.
"""
import threading
import time
import uuid
from enum import Enum
from typing import Optional


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class Job:
    def __init__(self, job_id: str):
        self.id = job_id
        self.status = JobStatus.PENDING
        self.progress = 0  # 0-100
        self.stage = "menunggu"
        self.logs: list[str] = []
        self.error: Optional[str] = None
        self.result_summary: dict = {}
        self.created_at = time.time()
        self.updated_at = time.time()
        self._lock = threading.Lock()

    def log(self, message: str):
        with self._lock:
            self.logs.append(message)
            if len(self.logs) > 2000:
                self.logs = self.logs[-2000:]
            self.updated_at = time.time()

    def set_stage(self, stage: str, progress: int):
        with self._lock:
            self.stage = stage
            self.progress = progress
            self.updated_at = time.time()
        self.log(f"[STAGE] ({progress}%) {stage}")

    def set_status(self, status: JobStatus, error: str = None):
        with self._lock:
            self.status = status
            self.error = error
            self.updated_at = time.time()

    def to_dict(self, include_logs: bool = False, log_tail: int = 200):
        d = {
            "job_id": self.id,
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "error": self.error,
            "result_summary": self.result_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if include_logs:
            d["logs"] = self.logs[-log_tail:]
        return d


class JobStore:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self) -> Job:
        job_id = uuid.uuid4().hex[:12]
        job = Job(job_id)
        with self._lock:
            self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def latest(self) -> Optional[Job]:
        with self._lock:
            if not self._jobs:
                return None
            return max(self._jobs.values(), key=lambda j: j.created_at)


job_store = JobStore()
