# SIPEBAN

**SIPEBAN (Sistem Informasi Prediksi Beban)** adalah aplikasi web untuk
menampilkan, mengevaluasi, dan mengelola proses prediksi beban listrik. Aplikasi
ini dibuat sebagai dashboard analitik dengan backend API dan antarmuka web
terpisah.

> **Privasi data:** repository ini tidak ditujukan untuk membagikan dataset beban
> historis maupun data operasional. Data, file referensi, unggahan, model, dan
> hasil proses disediakan secara lokal dan dikecualikan dari commit oleh
> `.gitignore`.

## Gambaran aplikasi

SIPEBAN terdiri dari dua bagian:

- **Backend** menggunakan FastAPI. Backend menyediakan API untuk upload data,
  menjalankan pipeline training/evaluasi, menyajikan forecast dan hasil
  evaluasi, serta menyediakan fitur terkait prakiraan cuaca.
- **Frontend** menggunakan React dan Vite. Dashboard menyediakan halaman
  ringkasan, upload/training, forecast dengan beberapa rentang waktu,
  perbandingan deep-learning, cek cepat, dan unduh hasil.

Secara umum alurnya adalah:

```text
Dataset lokal → Upload → Training/evaluasi → API hasil → Dashboard
                                      └────→ Forecast dan analisis
```

Training berjalan sebagai job di backend. Dashboard dapat memantau statusnya
dan membaca hasil ketika tersedia. Forecast yang ditampilkan memerlukan file
referensi atau artefak lokal yang sesuai; file tersebut tidak disertakan di
repository publik.

## Fitur utama

- Upload dataset dalam format yang didukung backend.
- Menjalankan training dan evaluasi model secara asynchronous.
- Memantau status job training.
- Melihat forecast per jam, 30 menit, hari, minggu, bulan, dan tahun.
- Melihat evaluasi serta perbandingan model, termasuk eksperimen deep-learning.
- Menggunakan fitur cuaca dan integrasi prakiraan BMKG.
- Mengunduh hasil yang tersedia melalui dashboard.
- Mengakses dokumentasi API interaktif melalui Swagger UI.

Ketersediaan hasil forecast maupun evaluasi bergantung pada konfigurasi dan
file lokal. Beberapa model atau eksperimen membutuhkan sumber daya komputasi
yang besar.

## Struktur repository

```text
backend_clean/
├── app/
│   ├── main.py          # Inisialisasi FastAPI dan router
│   ├── routers/         # Endpoint upload, training, hasil, dan cuaca
│   ├── pipeline/        # Pemrosesan data dan eksperimen model
│   └── data/            # Data referensi lokal (tidak masuk repository)
├── scripts/             # Skrip utilitas
├── storage/             # Upload, model, dan hasil lokal (tidak masuk repository)
└── requirements.txt

frontend-react/
├── src/
│   ├── api/             # Klien API
│   ├── components/      # Komponen antarmuka
│   ├── views/           # Halaman dashboard
│   └── stores/          # State aplikasi
├── .env.example
└── package.json
```

## Teknologi

| Bagian | Teknologi |
|---|---|
| Backend API | Python, FastAPI, Uvicorn |
| Pengolahan data | Pandas, NumPy, scikit-learn |
| Model | XGBoost, AutoGluon, LSTM |
| Frontend | React 18, Vite, React Router |
| Visualisasi | Chart.js |
| State frontend | Zustand |

## Persyaratan

- Python **3.10 atau lebih baru**
- Node.js dan npm
- Koneksi internet untuk instalasi dependency dan pengambilan prakiraan cuaca
- Ruang disk dan memori yang memadai. AutoGluon dan eksperimen deep-learning
  dapat membutuhkan instalasi besar dan waktu komputasi yang lama.

## Menjalankan backend

Buka PowerShell pada folder proyek, lalu jalankan:

```powershell
cd backend_clean
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend berjalan di `http://localhost:8000`.

- Swagger UI: `http://localhost:8000/docs`
- Status API: `http://localhost:8000/api/health`

Dependensi AutoGluon dan model deep-learning berukuran besar. Jika instalasi
atau training gagal karena keterbatasan sumber daya, tinjau konfigurasi dan
opsi pada request training di dokumentasi API.

## Menjalankan frontend

Buka terminal PowerShell kedua dari folder proyek:

```powershell
cd frontend-react
npm ci
Copy-Item .env.example .env
npm run dev
```

Dashboard berjalan di `http://localhost:5173`. Secara default frontend
menghubungi backend di `http://localhost:8000`, sesuai konfigurasi pada
`.env.example`. Jalankan backend terlebih dahulu.

Untuk membuat dan melihat build produksi:

```powershell
npm run build
npm run preview
```

Hosting frontend perlu mengarahkan rute aplikasi kembali ke `index.html`
(SPA fallback).

## Alur upload dan training

1. Pastikan dataset tersedia secara lokal dan Anda memiliki izin untuk
   menggunakannya.
2. Buka **Upload & Training** pada dashboard, atau gunakan `POST /api/upload`
   melalui Swagger UI.
3. Backend menerima file `.zip` atau `.csv`. CSV bersih menggunakan kolom
   `timestamp` dan `beban_mw`; ZIP mengikuti struktur data yang diproses oleh
   pipeline backend.
4. Gunakan `input_mode` dan `input_path` dari respons upload untuk memulai
   `POST /api/train`.
5. Pantau `GET /api/train/{job_id}/status` hingga job selesai.
6. Baca hasil melalui dashboard atau endpoint pada `/api/results/`.

## Endpoint yang sering digunakan

Semua endpoint memiliki awalan `/api`. Berikut beberapa contoh:

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | Memeriksa status backend |
| `POST /api/upload` | Mengunggah dataset |
| `POST /api/train` | Memulai job training |
| `GET /api/train/{job_id}/status` | Memantau job training |
| `GET /api/results/dashboard` | Mengambil ringkasan dashboard |
| `GET /api/results/forecast/hourly` | Forecast per jam |
| `GET /api/results/forecast/30min` | Forecast per 30 menit |
| `GET /api/results/forecast/daily` | Forecast harian |
| `GET /api/results/forecast/weekly` | Forecast mingguan |
| `GET /api/results/forecast/monthly` | Forecast bulanan |
| `GET /api/results/forecast/yearly` | Ringkasan tahunan |
| `GET /api/results/forecast/model-vs-excel` | Perbandingan model dan referensi |

Daftar endpoint dan skema request/response yang paling akurat tersedia pada
Swagger UI di `http://localhost:8000/docs` setelah backend berjalan.

## Data dan privasi

Folder berikut dikecualikan dari commit baru melalui `.gitignore`:

- `backend_clean/app/data/` — file data referensi lokal.
- `backend_clean/storage/` — unggahan, model, dan hasil proses lokal.

Jangan menambahkan dataset beban, file operasional, kredensial, atau data
terbatas ke repository publik. Sebelum commit, tinjau daftar file yang akan
diunggah. Aturan `.gitignore` tidak menghapus file yang sudah pernah dilacak
Git; file lokal tetap ada di komputer dan perlu disediakan terpisah untuk
menjalankan fitur yang membutuhkannya.

## Dokumentasi tambahan

- [Dokumentasi frontend](frontend-react/README.md)
