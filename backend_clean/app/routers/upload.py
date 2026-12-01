import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import UPLOAD_DIR

router = APIRouter(prefix="/api/upload", tags=["upload"])


@router.post("")
async def upload_file(file: UploadFile = File(...)):
    """Upload data mentah:
    - .zip -> folder per tahun (2021/, 2022/, ...), tiap folder berisi CSV per bulan format PLN
    - .csv -> sudah bersih, kolom `timestamp`, `beban_mw`

    Mengembalikan `input_mode` dan `input_path` untuk dipakai memanggil POST /api/train.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".zip", ".csv"):
        raise HTTPException(400, "Hanya file .zip atau .csv yang didukung.")

    dest_path = UPLOAD_DIR / file.filename
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    input_mode = "zip" if suffix == ".zip" else "csv"
    return {
        "filename": file.filename,
        "input_mode": input_mode,
        "input_path": str(dest_path),
        "size_bytes": dest_path.stat().st_size,
    }
