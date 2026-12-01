"""Pembanding LSTM untuk forecasting beban listrik.

Model ini dibuat sebagai alternatif perbandingan terhadap XGBoost + AutoGluon,
bukan sebagai model utama. Ia bekerja pada grid 30 menit dan memakai window
48 langkah (setara 24 jam) untuk membangun sequence dari fitur numerik.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_sequences(df: pd.DataFrame, feature_cols: list[str], target_col: str, time_steps: int = 24):
    if len(df) <= time_steps:
        return np.empty((0, time_steps, len(feature_cols)), dtype=np.float32), np.empty((0,), dtype=np.float32)

    X = []
    y = []
    feature_values = df[feature_cols].to_numpy(dtype=np.float32)
    target_values = df[target_col].to_numpy(dtype=np.float32)

    for i in range(time_steps, len(df)):
        X.append(feature_values[i - time_steps:i])
        y.append(target_values[i])

    return np.stack(X, axis=0).astype(np.float32), np.asarray(y, dtype=np.float32)


def resample_features_30min(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> pd.DataFrame:
    """Bentuk grid 30 menit untuk LSTM tanpa mengubah pipeline hourly utama.

    Dataset utama proyek tetap hourly; titik :30 dibentuk dengan interpolasi time-based
    agar model LSTM dapat menghasilkan prediksi pada interval 30 menit secara konsisten.
    """
    columns = ["timestamp", *feature_cols, target_col]
    source = df[columns].copy()
    source["timestamp"] = pd.to_datetime(source["timestamp"])
    source = source.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    grid = pd.date_range(source.index.min(), source.index.max(), freq="30min")
    result = source.reindex(grid).interpolate(method="time").ffill().bfill()
    result.index.name = "timestamp"
    return result.reset_index()


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.regressor(out).squeeze(-1)


def train_lstm(
    train_feat: pd.DataFrame,
    feature_cols: list[str],
    target: str,
    time_steps: int = 24,
    hidden_size: int = 64,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
    log_fn=print,
):
    """Latih LSTM regressor pada train_feat. Hanya dipakai sebagai model pembanding."""
    _set_seed(seed)
    feature_values = train_feat[feature_cols].to_numpy(dtype=np.float32)
    target_values = train_feat[target].to_numpy(dtype=np.float32)
    feature_mean = feature_values.mean(axis=0)
    feature_scale = feature_values.std(axis=0)
    feature_scale[feature_scale < 1e-6] = 1.0
    target_mean = float(target_values.mean())
    target_scale = float(target_values.std())
    if target_scale < 1e-6:
        target_scale = 1.0

    scaled_train = train_feat.copy()
    scaled_train[feature_cols] = (feature_values - feature_mean) / feature_scale
    scaled_train[target] = (target_values - target_mean) / target_scale
    X_seq, y_seq = _build_sequences(scaled_train, feature_cols, target, time_steps=time_steps)

    if len(X_seq) == 0:
        raise ValueError(
            f"Data train terlalu pendek untuk membentuk sequence LSTM. "
            f"Dibutuhkan minimal {time_steps + 1} baris, tetapi hanya {len(train_feat)} baris yang tersedia."
        )

    dataset = TensorDataset(torch.tensor(X_seq), torch.tensor(y_seq))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRegressor(input_size=len(feature_cols), hidden_size=hidden_size).to(device)
    model._feature_mean = feature_mean
    model._feature_scale = feature_scale
    model._target_mean = target_mean
    model._target_scale = target_scale
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        epoch_loss = running_loss / len(dataset)
        if epoch % 10 == 0 or epoch == 1:
            log_fn(f"[LSTM] epoch={epoch}/{epochs} | loss={epoch_loss:.6f}")

    log_fn(
        f"[LSTM] training selesai: {len(train_feat):,} baris 30-menit, sequence={time_steps}, "
        f"hidden_size={hidden_size}, epochs={epochs}."
    )
    return model, {
        "time_steps": time_steps,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "normalized": True,
    }


def predict_lstm(model, df: pd.DataFrame, feature_cols: list[str], target: str, time_steps: int = 24, log_fn=print):
    """Prediksi pada df. Output searah dengan index data setelah sequence window awal."""
    feature_mean = getattr(model, "_feature_mean", None)
    feature_scale = getattr(model, "_feature_scale", None)
    target_mean = getattr(model, "_target_mean", 0.0)
    target_scale = getattr(model, "_target_scale", 1.0)
    scaled_df = df.copy()
    if feature_mean is not None and feature_scale is not None:
        scaled_df[feature_cols] = (
            scaled_df[feature_cols].to_numpy(dtype=np.float32) - feature_mean
        ) / feature_scale
        scaled_df[target] = (
            scaled_df[target].to_numpy(dtype=np.float32) - target_mean
        ) / target_scale
    X_seq, _ = _build_sequences(scaled_df, feature_cols, target, time_steps=time_steps)
    if len(X_seq) == 0:
        log_fn("[LSTM] Tidak ada sequence yang bisa diprediksi; output prediksi kosong.")
        return np.empty((0,), dtype=float)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_seq).to(device))
    pred_np = pred.cpu().numpy().astype(float) * target_scale + target_mean
    log_fn(f"[LSTM] prediksi selesai untuk {len(pred_np):,} row sequence.")
    return pred_np


def train_lstm_univariate_hourly(
    history_df: pd.DataFrame,
    target: str = "beban_mw",
    time_steps: int = 48,
    hidden_size: int = 64,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    seed: int = 42,
    log_fn=print,
):
    """Train a genuine hourly univariate LSTM for recursive 2026 forecasting.

    This model intentionally uses only past load values, so future 2026 values are
    generated recursively rather than copied from the Excel reference.
    """
    _set_seed(seed)
    values = pd.to_numeric(history_df[target], errors="coerce").dropna().to_numpy(dtype=np.float32)
    if len(values) <= time_steps:
        raise ValueError(f"Data LSTM terlalu pendek: {len(values)} baris, minimal {time_steps + 1}.")

    mean = float(values.mean())
    scale = float(values.std()) or 1.0
    scaled = (values - mean) / scale
    X = np.stack([scaled[i-time_steps:i] for i in range(time_steps, len(scaled))]).astype(np.float32)
    y = scaled[time_steps:].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRegressor(input_size=1, hidden_size=hidden_size).to(device)
    model._univariate_mean = mean
    model._univariate_scale = scale
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X).unsqueeze(-1), torch.tensor(y)), batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        if epoch == 1 or epoch % 10 == 0:
            log_fn(f"[LSTM-FORECAST] epoch={epoch}/{epochs} | loss={total / len(loader.dataset):.6f}")

    return model, {
        "time_steps": time_steps,
        "hidden_size": hidden_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "target": target,
        "mode": "univariate_hourly_recursive",
    }


def forecast_lstm_univariate_hourly(
    model,
    history_df: pd.DataFrame,
    future_index: pd.DatetimeIndex,
    target: str = "beban_mw",
    time_steps: int = 48,
    log_fn=print,
) -> pd.DataFrame:
    """Recursive hourly LSTM forecast. Excel is NOT used to generate the raw model output."""
    values = pd.to_numeric(history_df[target], errors="coerce").dropna().tolist()
    if len(values) < time_steps:
        raise ValueError("History LSTM tidak cukup untuk recursive forecast.")
    mean = float(getattr(model, "_univariate_mean", 0.0))
    scale = float(getattr(model, "_univariate_scale", 1.0)) or 1.0
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for _ in future_index:
            window = np.asarray(values[-time_steps:], dtype=np.float32)
            window = ((window - mean) / scale).reshape(1, time_steps, 1)
            pred_scaled = float(model(torch.tensor(window, dtype=torch.float32, device=device)).cpu().item())
            pred = pred_scaled * scale + mean
            pred = max(0.0, float(pred))
            values.append(pred)
            preds.append(pred)
    log_fn(f"[LSTM-FORECAST] recursive forecast selesai: {len(preds):,} jam")
    return pd.DataFrame({"timestamp": future_index, "prediksi_lstm_mw": preds})
