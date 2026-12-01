# Dashboard Prediksi Beban Listrik PLN UP2D Riau (Frontend — React)

Frontend **React 18 + Vite** untuk backend FastAPI *API Prediksi Beban Listrik PLN Langgam*.
Ini adalah hasil migrasi dari versi Vue 3: tampilan, rute, dan perilaku halaman dipertahankan,
dan backend **tidak perlu diubah** (semua endpoint `/api/...` sama).

## Instalasi & Menjalankan

```bash
npm install
cp .env.example .env   # sesuaikan VITE_API_BASE_URL jika backend tidak di localhost:8000
npm run dev            # buka http://localhost:5173
```

Pastikan backend berjalan (`python -m uvicorn app.main:app --reload --port 8000`).
CORS backend harus mengizinkan `http://localhost:5173`.

Build produksi:

```bash
npm run build
npm run preview
```

> Saat di-hosting, server perlu mengarahkan semua path ke `index.html` (SPA fallback)
> karena rute memakai `BrowserRouter` (sama seperti `createWebHistory` di Vue Router).

## Pemetaan Vue → React

| Vue                              | React                                              |
|----------------------------------|----------------------------------------------------|
| `*.vue` (SFC)                    | Komponen fungsi `*.jsx` + file `.css` terpisah     |
| Vue Router                       | React Router v6 (`NavLink`, `Routes`, `lazy`)      |
| Pinia `stores/train.js`          | Zustand `stores/train.js`                          |
| composable `useApiResource`      | custom hook `hooks/useApiResource.js`              |
| `ref` / `computed` / `watch`     | `useState` / `useMemo` / `useEffect`               |
| `<style scoped>`                 | CSS biasa dengan prefix kelas halaman (mis. `.daily-page .dl-hint`) |
| `<transition>`                   | CSS `@keyframes` (animasi masuk saja)              |

`src/api/index.js` dan `src/utils/*` disalin tanpa perubahan.

## Struktur Proyek

```
src/
├── api/index.js           # klien fetch untuk semua endpoint backend
├── stores/train.js        # Zustand: state upload & job training (polling 2,5 dtk)
├── hooks/                 # useApiResource: loading/error/empty helper
├── components/            # AppNavbar, BaseChart (Chart.js), MeterCard, StateBox, dll.
├── views/                 # 1 halaman per rute (lihat App.jsx)
├── utils/                 # format angka/tanggal, CSV, blok waktu cuaca
└── styles/theme.css       # design tokens tema gelap PLN
```

## Rute

| Path                  | Halaman                      |
|-----------------------|------------------------------|
| `/`                   | Dashboard                    |
| `/upload-training`    | Upload & Training            |
| `/prediksi/jam`       | Forecast per jam (cuaca)     |
| `/prediksi/30-menit`  | Forecast per 30 menit        |
| `/prediksi/hari`      | Forecast harian              |
| `/prediksi/minggu`    | Forecast mingguan            |
| `/prediksi/bulan`     | Forecast bulanan             |
| `/prediksi/tahun`     | Ringkasan tahunan            |
| `/prediksi/deep-learning` | Perbandingan deep-learning |
| `/cek-cepat`          | Cek cepat beban              |
| `/unduh-data`         | Download CSV                 |

## Catatan Teknis

- **StrictMode tidak dipakai** (`src/main.jsx`). Halaman Per 30 Menit memanggil endpoint BMKG saat
  mount; StrictMode di mode dev akan memanggilnya dua kali.
- `BaseChart` membuat ulang grafik saat `type`/`data`/`options` berubah identitasnya, jadi
  data grafik di setiap halaman dibuat dengan `useMemo`.
- Log debug `console.log` di `useApiResource` versi Vue tidak dibawa ke versi React.
- Backend dan cara menjalankan keseluruhan aplikasi: lihat [README utama](../README.md).
