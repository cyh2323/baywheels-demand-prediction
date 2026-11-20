import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.config import PROCESSED_DATA_DIR

SEQ_LENGTH = 24
BATCH_SIZE = 4096
EPOCHS = 8
PATIENCE = 2
LEARNING_RATE = 0.001
HIDDEN_DIM = 32
NUM_LAYERS = 1
RANDOM_SEED = 42

CONTINUOUS_FEATURE_COLUMNS = [
    "outflow",
    "inflow",
    "net_flow",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "outflow_lag_168",
    "inflow_lag_168",
    "net_flow_lag_168",
]
BINARY_FEATURE_COLUMNS = [
    "is_weekend",
    "is_semester_active",
]
CYCLIC_FEATURE_COLUMNS = [
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
]
DYNAMIC_FEATURE_COLUMNS = (
    CONTINUOUS_FEATURE_COLUMNS
    + BINARY_FEATURE_COLUMNS
    + CYCLIC_FEATURE_COLUMNS
)

STATIC_FEATURE_COLUMNS = ["capacity", *[f"emb_{i}" for i in range(16)]]
TARGET_COLUMNS = ("outflow", "inflow", "net_flow")


def encode_cyclic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour and weekday as continuous cyclic sine/cosine features."""
    df = df.copy()
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"].astype(float) / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"].astype(float) / 24.0)
    df["day_of_week_sin"] = np.sin(
        2.0 * np.pi * df["day_of_week"].astype(float) / 7.0
    )
    df["day_of_week_cos"] = np.cos(
        2.0 * np.pi * df["day_of_week"].astype(float) / 7.0
    )
    return df

class StationDemandLSTM(nn.Module):
    """LSTM model for predicting station demand."""

    def __init__(self, dynamic_dim: int, static_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size = dynamic_dim, 
            hidden_size = hidden_dim, 
            num_layers = num_layers, 
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
            )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + static_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, seq_x: torch.Tensor, static_x: torch.Tensor) -> torch.Tensor:
        _, (lstm_out, _) = self.lstm(seq_x)
        last_hidden = lstm_out[-1]
        combined = torch.cat((last_hidden, static_x), dim=1)
        return self.head(combined)

def build_sliding_windows(
    df: pd.DataFrame,
    dynamic_features: list[str],
    static_features: list[str],
    target_columns: list[str],
    seq_length: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding windows of dynamic features and static features for LSTM training."""
    seq_x_list, static_x_list, y_list, ts_list = [], [], [], []
    
    for _, group in df.groupby("station_id", sort=False):
        if len(group) <= seq_length:
            continue

        dynamic_data = group[dynamic_features].to_numpy(dtype=np.float32)
        static_data = group[static_features].to_numpy(dtype=np.float32)
        targets = group[list(target_columns)].to_numpy(dtype=np.float32)
        ts_data = group["timestamp_hour"].to_numpy()

        for i in range(len(group) - seq_length):
            target_index = i + seq_length
            window_timestamps = ts_data[i:target_index + 1]
            timestamp_diffs = np.diff(window_timestamps)
            if (
                np.any(timestamp_diffs != np.timedelta64(1, "h"))
                or window_timestamps[-1] - window_timestamps[0]
                != np.timedelta64(24, "h")
            ):
                continue
            seq_x_list.append(dynamic_data[i:i + seq_length])
            static_x_list.append(static_data[target_index])
            y_list.append(targets[target_index])
            ts_list.append(ts_data[target_index])
        
    return (
        np.array(seq_x_list, dtype=np.float32),
        np.array(static_x_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        np.array(ts_list)
    )

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R2 for actual and predicted values."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred))
    }

def main() -> None:
    """Train and evaluate the LSTM model for station demand prediction."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    panel_path = PROCESSED_DATA_DIR / "hourly_station_demand.parquet"
    panel = pd.read_parquet(panel_path)
    embeddings_path = PROCESSED_DATA_DIR / "station_embeddings.parquet"
    embeddings = pd.read_parquet(embeddings_path, columns=["station_id", *[f"emb_{i}" for i in range(16)]])

    df = panel.merge(embeddings, on="station_id", how="left", validate="many_to_one")
    df = df.dropna(subset=["outflow_lag_168"]).sort_values(by=["station_id", "timestamp_hour"]).reset_index(drop=True)
    df = df[df["timestamp_hour"] < pd.Timestamp("2026-10-01")].reset_index(drop=True)

    raw_target_columns = {
        "outflow": "__raw_outflow",
        "inflow": "__raw_inflow",
        "net_flow": "__raw_net_flow",
    }
    for target, raw_column in raw_target_columns.items():
        df[raw_column] = df[target]

    train_mask = df["timestamp_hour"] < pd.Timestamp("2026-09-01")
    df = encode_cyclic_features(df)
    dynamic_scaler = StandardScaler().fit(
        df.loc[train_mask, CONTINUOUS_FEATURE_COLUMNS]
    )
    static_scaler = StandardScaler().fit(df.loc[train_mask, STATIC_FEATURE_COLUMNS])

    df[CONTINUOUS_FEATURE_COLUMNS] = dynamic_scaler.transform(
        df[CONTINUOUS_FEATURE_COLUMNS]
    ).astype(np.float32)
    df[STATIC_FEATURE_COLUMNS] = static_scaler.transform(df[STATIC_FEATURE_COLUMNS]).astype(np.float32)

    scaled_target_columns = {
        "outflow": "__scaled_outflow",
        "inflow": "__scaled_inflow",
        "net_flow": "__scaled_net_flow",
    }
    for target, scaled_column in scaled_target_columns.items():
        df[scaled_column] = df[target]

    logging.info("Building sliding windows for training and validation.")
    seq_x, static_x, y, timestamps = build_sliding_windows(
        df,
        dynamic_features=DYNAMIC_FEATURE_COLUMNS,
        static_features=STATIC_FEATURE_COLUMNS,
        target_columns=tuple(scaled_target_columns.values()),
        seq_length=SEQ_LENGTH
    )

    is_train = timestamps < np.datetime64("2026-09-01")
    is_val = (timestamps >= np.datetime64("2026-09-01")) & (timestamps < np.datetime64("2026-10-01"))

    train_dataset = TensorDataset(
        torch.from_numpy(seq_x[is_train]),
        torch.from_numpy(static_x[is_train]),
        torch.from_numpy(y[is_train])
    )
    val_dataset = TensorDataset(
        torch.from_numpy(seq_x[is_val]),
        torch.from_numpy(static_x[is_val]),
        torch.from_numpy(y[is_val])
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    logging.info(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

    model = StationDemandLSTM(
        dynamic_dim=len(DYNAMIC_FEATURE_COLUMNS),
        hidden_dim=HIDDEN_DIM,
        static_dim=len(STATIC_FEATURE_COLUMNS),
        num_layers=NUM_LAYERS
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_preds = np.ndarray([])
    no_improvement_epochs = 0
    y_val_true = y[is_val]

    for epoch in range(EPOCHS):
        model.train()
        train_losses = 0.0
        for seq_batch, static_batch, y_batch in train_loader:
            seq_batch, static_batch, y_batch = seq_batch.to(device), static_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(seq_batch, static_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_losses += loss.item() * seq_batch.size(0)
        train_loss = train_losses / len(train_loader.dataset)

        model.eval()
        val_losses = 0.0
        val_preds = []

        with torch.no_grad():
            for seq_batch, static_batch, y_batch in val_loader:
                seq_batch, static_batch, y_batch = seq_batch.to(device), static_batch.to(device), y_batch.to(device)
                outputs = model(seq_batch, static_batch)
                loss = criterion(outputs, y_batch)
                val_losses += loss.item() * seq_batch.size(0)
                val_preds.append(outputs.cpu().numpy())
        val_loss = val_losses / len(val_loader.dataset)

        logging.info(f"Epoch {epoch + 1}/{EPOCHS} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_preds = np.concatenate(val_preds, axis=0)
            no_improvement_epochs = 0
            torch.save(model.state_dict(), PROCESSED_DATA_DIR / "lstm_model.pt")
        else:
            no_improvement_epochs += 1
            if no_improvement_epochs >= PATIENCE:
                logging.info("Early stopping triggered.")
                break

    assert best_preds is not None
    best_preds[:, 0] = np.clip(best_preds[:, 0], 0.0, None)
    best_preds[:, 1] = np.clip(best_preds[:, 1], 0.0, None)

    scaled_y_val_true = y_val_true.copy()
    for idx, target in enumerate(TARGET_COLUMNS):
        continuous_index = CONTINUOUS_FEATURE_COLUMNS.index(target)
        y_val_true[:, idx] = (
            scaled_y_val_true[:, idx] * dynamic_scaler.scale_[continuous_index]
            + dynamic_scaler.mean_[continuous_index]
        )
        best_preds[:, idx] = (
            best_preds[:, idx] * dynamic_scaler.scale_[continuous_index]
            + dynamic_scaler.mean_[continuous_index]
        )
    best_preds[:, 0] = np.clip(best_preds[:, 0], 0.0, None)
    best_preds[:, 1] = np.clip(best_preds[:, 1], 0.0, None)

    results = []
    for idx, target in enumerate(TARGET_COLUMNS):
        metrics = calculate_metrics(y_val_true[:, idx], best_preds[:, idx])
        results.append({"Target": target, **metrics})
        logging.info(f"Validation metrics for {target}: {metrics}")

    summary = pd.DataFrame(results)
    output_path = PROCESSED_DATA_DIR / "lstm_evaluation_metrics.csv"
    summary.to_csv(output_path, index=False)

    print("\n September 2026 Validation Metrics (LSTM + Station2Vec):")
    print(summary.to_string(index=False, float_format="%.6f"))

if __name__ == "__main__":
    main()