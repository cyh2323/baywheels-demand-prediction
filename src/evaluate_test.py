"""Run the final sealed October benchmark and rebalancing simulation."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PROCESSED_DATA_DIR
from src.train_lstm import (
    CONTINUOUS_FEATURE_COLUMNS,
    BINARY_FEATURE_COLUMNS,
    CYCLIC_FEATURE_COLUMNS,
    DYNAMIC_FEATURE_COLUMNS,
    HIDDEN_DIM,
    NUM_LAYERS,
    SEQ_LENGTH,
    STATIC_FEATURE_COLUMNS,
    StationDemandLSTM,
    encode_cyclic_features,
)


TARGET_COLUMNS = ("outflow", "inflow", "net_flow")
RUSH_HOURS = [7, 8, 9]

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
    "net_flow_rolling_mean_3h",
]

LR_CATEGORICAL_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "is_semester_active",
    "station_cluster",
]
LR_CONTINUOUS_COLUMNS = [
    column
    for column in BASE_FEATURE_COLUMNS
    if column not in LR_CATEGORICAL_COLUMNS
]


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE, and R2."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the panel and embeddings and return the aligned October test frame."""
    panel = pd.read_parquet(PROCESSED_DATA_DIR / "hourly_station_demand.parquet")
    embeddings = pd.read_parquet(
        PROCESSED_DATA_DIR / "station_embeddings.parquet",
        columns=["station_id", "station_cluster", *[
            f"emb_{index}" for index in range(16)
        ]],
    )

    panel["timestamp_hour"] = pd.to_datetime(
        panel["timestamp_hour"], format="mixed", errors="coerce"
    )
    panel = (
        panel.dropna(subset=["outflow_lag_168"])
        .merge(
            embeddings,
            on="station_id",
            how="left",
            validate="many_to_one",
        )
        .sort_values(["station_id", "timestamp_hour"])
        .reset_index(drop=True)
    )

    october_mask = panel["timestamp_hour"] >= pd.Timestamp("2026-10-01")
    october = panel.loc[october_mask].copy().reset_index(drop=True)
    panel = encode_cyclic_features(panel)
    october = encode_cyclic_features(october)
    return panel, october


def find_lstm_weights() -> Path:
    """Return the best available pretrained LSTM checkpoint."""
    primary = PROCESSED_DATA_DIR / "lstm_model.pt"
    fallback = PROCESSED_DATA_DIR / "best_lstm_model.pt"
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        f"No LSTM checkpoint found at {primary} or {fallback}"
    )


def predict_lstm(
    panel: pd.DataFrame,
    october: pd.DataFrame,
) -> pd.DataFrame:
    """Generate 24-hour context LSTM predictions for every October station row."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dynamic_scaler = StandardScaler().fit(
        panel.loc[
            panel["timestamp_hour"] < pd.Timestamp("2026-09-01"),
            CONTINUOUS_FEATURE_COLUMNS,
        ]
    )
    static_scaler = StandardScaler().fit(
        panel.loc[
            panel["timestamp_hour"] < pd.Timestamp("2026-09-01"),
            STATIC_FEATURE_COLUMNS,
        ]
    )

    context_start = pd.Timestamp("2026-09-30")
    lstm_panel = panel.loc[
        panel["timestamp_hour"] >= context_start
    ].copy()
    lstm_panel[CONTINUOUS_FEATURE_COLUMNS] = dynamic_scaler.transform(
        lstm_panel[CONTINUOUS_FEATURE_COLUMNS]
    ).astype(np.float32)
    lstm_panel[STATIC_FEATURE_COLUMNS] = static_scaler.transform(
        lstm_panel[STATIC_FEATURE_COLUMNS]
    ).astype(np.float32)

    model = StationDemandLSTM(
        dynamic_dim=len(DYNAMIC_FEATURE_COLUMNS),
        static_dim=len(STATIC_FEATURE_COLUMNS),
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    )
    model.load_state_dict(
        torch.load(find_lstm_weights(), map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    predictions: list[dict[str, object]] = []
    for station_id, station_group in lstm_panel.groupby(
        "station_id", sort=False
    ):
        station_group = station_group.sort_values("timestamp_hour").reset_index(
            drop=True
        )
        if len(station_group) < SEQ_LENGTH + 1:
            continue

        dynamic = station_group[DYNAMIC_FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )
        static = station_group[STATIC_FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )
        timestamps = station_group["timestamp_hour"].to_numpy()

        batch_dynamic: list[np.ndarray] = []
        batch_static: list[np.ndarray] = []
        batch_timestamps: list[np.datetime64] = []
        for index in range(SEQ_LENGTH, len(station_group)):
            if timestamps[index] < np.datetime64("2026-10-01"):
                continue
            window_timestamps = timestamps[
                index - SEQ_LENGTH:index + 1
            ]
            timestamp_diffs = np.diff(window_timestamps)
            if (
                np.any(timestamp_diffs != np.timedelta64(1, "h"))
                or window_timestamps[-1] - window_timestamps[0]
                != np.timedelta64(24, "h")
            ):
                continue
            batch_dynamic.append(dynamic[index - SEQ_LENGTH:index])
            batch_static.append(static[index])
            batch_timestamps.append(timestamps[index])

        if not batch_dynamic:
            continue

        with torch.no_grad():
            seq_tensor = torch.from_numpy(
                np.asarray(batch_dynamic, dtype=np.float32)
            ).to(device)
            static_tensor = torch.from_numpy(
                np.asarray(batch_static, dtype=np.float32)
            ).to(device)
            predicted = model(seq_tensor, static_tensor).cpu().numpy()

        for target_index, target in enumerate(TARGET_COLUMNS):
            continuous_index = CONTINUOUS_FEATURE_COLUMNS.index(target)
            predicted[:, target_index] = (
                predicted[:, target_index]
                * dynamic_scaler.scale_[continuous_index]
                + dynamic_scaler.mean_[continuous_index]
            )
        predicted[:, 0] = np.clip(predicted[:, 0], 0.0, None)
        predicted[:, 1] = np.clip(predicted[:, 1], 0.0, None)
        for timestamp, values in zip(batch_timestamps, predicted):
            predictions.append(
                {
                    "station_id": station_id,
                    "timestamp_hour": pd.Timestamp(timestamp),
                    "lstm_outflow": values[0],
                    "lstm_inflow": values[1],
                    "lstm_net_flow": values[2],
                }
            )

    lstm_predictions = pd.DataFrame(predictions)
    october = october.merge(
        lstm_predictions,
        on=["station_id", "timestamp_hour"],
        how="inner",
        validate="one_to_one",
    )
    return october


def evaluate_seasonal_naive(test: pd.DataFrame) -> list[dict[str, object]]:
    """Evaluate the direct 168-hour seasonal naive model."""
    lag_columns = {
        "outflow": "outflow_lag_168",
        "inflow": "inflow_lag_168",
        "net_flow": "net_flow_lag_168",
    }
    results: list[dict[str, object]] = []
    for target in TARGET_COLUMNS:
        lag_column = lag_columns[target]
        predictions = test[lag_column].to_numpy(dtype=np.float64)
        if target in {"outflow", "inflow"}:
            predictions = np.clip(predictions, 0.0, None)
        metrics = calculate_metrics(
            test[target].to_numpy(dtype=np.float64),
            predictions,
        )
        results.append(
            {"Target": target, "Model": "Seasonal Naive (168h)", **metrics}
        )
    return results


def evaluate_linear_regression(
    panel: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Fit LinearRegression models with scaled continuous and encoded categorical features."""
    train = panel.loc[panel["timestamp_hour"] < pd.Timestamp("2026-10-01")].copy()
    lr_columns = LR_CONTINUOUS_COLUMNS + LR_CATEGORICAL_COLUMNS
    preprocessor = ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), LR_CONTINUOUS_COLUMNS),
            (
                "categorical",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                LR_CATEGORICAL_COLUMNS,
            ),
        ]
    )

    results: list[dict[str, object]] = []
    for target in TARGET_COLUMNS:
        required = lr_columns + [target]
        train_valid = train.dropna(subset=required)
        test_valid = test.dropna(subset=required)
        model = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("lr", LinearRegression()),
            ]
        )
        model.fit(train_valid[lr_columns], train_valid[target])
        predictions = model.predict(test_valid[lr_columns])
        if target in {"outflow", "inflow"}:
            predictions = np.clip(predictions, 0.0, None)

        metrics = calculate_metrics(
            test_valid[target].to_numpy(dtype=np.float64),
            predictions,
        )
        results.append({"Target": target, "Model": "Linear Regression", **metrics})
        test.loc[test_valid.index, f"lr_{target}"] = predictions

    return results, test


def evaluate_xgboost(
    panel: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    """Fit and evaluate XGBoost models using base and Station2Vec features."""
    train = panel.loc[panel["timestamp_hour"] < pd.Timestamp("2026-10-01")].copy()
    embedding_columns = [f"emb_{index}" for index in range(16)]
    features = BASE_FEATURE_COLUMNS + ["station_cluster", *embedding_columns]

    train["station_cluster"] = train["station_cluster"].astype("category")
    test["station_cluster"] = test["station_cluster"].astype("category")
    results: list[dict[str, object]] = []

    for target in TARGET_COLUMNS:
        required = features + [target]
        train_valid = train.dropna(subset=required)
        test_valid = test.dropna(subset=required)
        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            tree_method="hist",
            enable_categorical=True,
            n_jobs=-1,
        )
        model.fit(
            train_valid[features],
            train_valid[target].to_numpy(dtype=np.float32),
            verbose=False,
        )
        predictions = model.predict(test_valid[features])
        if target in {"outflow", "inflow"}:
            predictions = np.clip(predictions, 0.0, None)
        test.loc[test_valid.index, f"xgb_{target}"] = predictions

        metrics = calculate_metrics(
            test_valid[target].to_numpy(dtype=np.float64),
            predictions,
        )
        results.append(
            {
                "Target": target,
                "Model": "XGBoost + Station2Vec",
                **metrics,
            }
        )
        logging.info("Finished XGBoost for %s", target)

    test["ensemble_net_flow"] = (
        0.5 * test["xgb_net_flow"] + 0.5 * test["lstm_net_flow"]
    )
    test["ensemble_outflow"] = (
        0.5 * test["xgb_outflow"]
        + 0.5 * test["lstm_outflow"]
    ).clip(lower=0.0)
    test["ensemble_inflow"] = (
        0.5 * test["xgb_inflow"]
        + 0.5 * test["lstm_inflow"]
    ).clip(lower=0.0)
    return results, test


def evaluate_lstm(test: pd.DataFrame) -> list[dict[str, object]]:
    """Evaluate the already aligned LSTM predictions."""
    results: list[dict[str, object]] = []
    for target in TARGET_COLUMNS:
        prediction_column = f"lstm_{target}"
        metrics = calculate_metrics(
            test[target].to_numpy(dtype=np.float64),
            test[prediction_column].to_numpy(dtype=np.float64),
        )
        results.append(
            {"Target": target, "Model": "LSTM + Station2Vec", **metrics}
        )
    return results


def evaluate_ensemble(test: pd.DataFrame) -> list[dict[str, object]]:
    """Evaluate the average of XGBoost and LSTM predictions."""
    results: list[dict[str, object]] = []
    for target in TARGET_COLUMNS:
        prediction_column = f"ensemble_{target}"
        metrics = calculate_metrics(
            test[target].to_numpy(dtype=np.float64),
            test[prediction_column].to_numpy(dtype=np.float64),
        )
        results.append(
            {"Target": target, "Model": "Ensemble (XGB + LSTM)", **metrics}
        )
    return results


def precision_at_20(
    actual_ranking: pd.Series,
    predicted_ranking: pd.Series,
) -> float:
    """Return overlap divided by 20 for two station rankings."""
    actual_top20 = set(actual_ranking.nsmallest(20).index)
    predicted_top20 = set(predicted_ranking.nsmallest(20).index)
    return len(actual_top20.intersection(predicted_top20)) / 20.0


def run_rebalancing_simulation(test: pd.DataFrame) -> pd.DataFrame:
    """Rank weekday morning depletion risk and calculate Precision@20."""
    rush = test.loc[
        (test["is_weekend"] == 0)
        & test["hour"].isin(RUSH_HOURS)
    ].copy()
    aggregated = rush.groupby("station_id", sort=False).agg(
        actual_net_flow=("net_flow", "mean"),
        xgb_net_flow=("xgb_net_flow", "mean"),
        lstm_net_flow=("lstm_net_flow", "mean"),
        ensemble_net_flow=("ensemble_net_flow", "mean"),
    )

    rows: list[dict[str, object]] = []
    for model in ("XGBoost", "LSTM", "Ensemble"):
        column = {
            "XGBoost": "xgb_net_flow",
            "LSTM": "lstm_net_flow",
            "Ensemble": "ensemble_net_flow",
        }[model]
        precision = precision_at_20(
            aggregated["actual_net_flow"],
            aggregated[column],
        )
        rows.append({"Model": model, "Precision@20": precision})
    return pd.DataFrame(rows)


def main() -> None:
    """Run sealed October evaluation and operational rebalancing simulation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("Loading and aligning October Test data")
    panel, test = load_data()

    logging.info("Generating 24-hour context LSTM predictions")
    test = predict_lstm(panel, test)
    logging.info("Aligned October Test rows: %d", len(test))

    results = evaluate_seasonal_naive(test)
    lr_results, test = evaluate_linear_regression(panel, test)
    results.extend(lr_results)
    xgb_results, test = evaluate_xgboost(panel, test)
    results.extend(xgb_results)
    results.extend(evaluate_lstm(test))
    results.extend(evaluate_ensemble(test))

    summary = pd.DataFrame(results).loc[
        :,
        ["Target", "Model", "MAE", "RMSE", "R2"],
    ]
    metrics_path = PROCESSED_DATA_DIR / "final_test_metrics.csv"
    summary.to_csv(metrics_path, index=False, float_format="%.6f")
    print("\nOctober 2026 Sealed Test Metrics")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved metrics to {metrics_path}")

    logging.info("Running weekday morning rebalancing simulation")
    simulation = run_rebalancing_simulation(test)
    simulation_path = PROCESSED_DATA_DIR / "rebalancing_simulation.csv"
    simulation.to_csv(simulation_path, index=False, float_format="%.6f")
    print("\nWeekday Morning Rebalancing Simulation")
    print(simulation.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved simulation to {simulation_path}")


if __name__ == "__main__":
    main()
