import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import './styles/theme.css'

// Catatan: <StrictMode> sengaja tidak dipakai. Beberapa halaman (mis. Per 30 Menit)
// memanggil endpoint BMKG saat mount; StrictMode di mode dev akan menjalankannya dua kali.
createRoot(document.getElementById('root')).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
)
