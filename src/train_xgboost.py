import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import PROCESSED_DATA_DIR

BASE_FEATURE_COLUMNS = [
    "capacity",
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_semester_active",
    "outflow_lag_1",
    "outflow_lag_2",
    "outflow_lag_3",
    "outflow_lag_24",
    "outflow_lag_168",
    "outflow_rolling_mean_3h",
    "inflow_lag_1",
    "inflow_lag_2",
    "inflow_lag_3",
    "inflow_lag_24",
    "inflow_lag_168",
    "inflow_rolling_mean_3h",
    "net_flow_lag_1",
    "net_flow_lag_2",
    "net_flow_lag_3",
    "net_flow_lag_24",
    "net_flow_lag_168",
    "net_flow_rolling_mean_3h"
]

EMBEDDING_FEATURE_COLUMNS = ["station_cluster", *[f"emb_{i}" for i in range(16)]]
TARGET_COLUMNS = ("outflow", "inflow", "net_flow")

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate evaluation metrics for predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}

def main() -> None:
    """Merge Station2Vec features, train XGBoost models, and evaluate on the validation set."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    
    panel_path = PROCESSED_DATA_DIR / "hourly_station_demand.parquet"
    panel = pd.read_parquet(panel_path)

    embedding_path = PROCESSED_DATA_DIR / "station_embeddings.parquet"
    embeddings = pd.read_parquet(embedding_path, columns=["station_id", *EMBEDDING_FEATURE_COLUMNS])
    
    df = panel.merge(embeddings, on="station_id", how="left", validate="many_to_one")
    df = df.dropna(subset=["outflow_lag_168"]).reset_index(drop=True)
    df["station_cluster"] = df["station_cluster"].astype("category")
    
    train_df = df[df["timestamp_hour"] < pd.Timestamp("2026-09-01")]
    val_df = df[(df["timestamp_hour"] >= pd.Timestamp("2026-09-01")) & (df["timestamp_hour"] < pd.Timestamp("2026-10-01"))]

    features = BASE_FEATURE_COLUMNS + EMBEDDING_FEATURE_COLUMNS
    x_train = train_df[features]
    x_val = val_df[features]
    
    result = []
    for target in TARGET_COLUMNS:
        logging.info(f"Training XGBoost model for {target}.")
        required_columns = features + [target]
        target_train_df = train_df.dropna(subset=required_columns)
        target_val_df = val_df.dropna(subset=required_columns)
        x_target_train = target_train_df[features]
        x_target_val = target_val_df[features]
        y_train = target_train_df[target].to_numpy(dtype=np.float32)
        y_val = target_val_df[target].to_numpy(dtype=np.float32)

        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=30,
            eval_metric="rmse",
            n_jobs=-1
        )
        model.fit(
            x_target_train,
            y_train,
            eval_set=[(x_target_val, y_val)],
            verbose=False,
        )

        y_pred = model.predict(x_target_val)
        if target in {"outflow", "inflow"}:
            y_pred = np.clip(y_pred, 0.0, None)
        metrics = calculate_metrics(y_val, y_pred)
        result.append({"target": target, **metrics})
        logging.info(f"Evaluation metrics for {target}: {metrics}")

    summary = pd.DataFrame(result)
    output_path = PROCESSED_DATA_DIR / "xgboost_evaluation_metrics.csv"
    summary.to_csv(output_path, index=False)

    print("\n September 2026 Validation Metrics (XGBoost + Station2Vec):")
    print(summary.to_string(index=False, float_format="%.6f"))

if __name__ == "__main__":
    main()