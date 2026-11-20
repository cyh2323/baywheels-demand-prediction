"""Evaluate seasonal-naive and linear-regression baselines."""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROCESSED_DATA_DIR


FEATURE_COLUMNS = [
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

TARGET_COLUMNS = ("outflow", "inflow", "net_flow")
SEASONAL_LAG_COLUMNS = {
    "outflow": "outflow_lag_168",
    "inflow": "inflow_lag_168",
    "net_flow": "net_flow_lag_168",
}


def load_evaluation_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the panel and create chronological train and validation splits."""
    panel_path = PROCESSED_DATA_DIR / "hourly_station_demand.parquet"
    panel = pd.read_parquet(panel_path)
    panel["timestamp_hour"] = pd.to_datetime(
        panel["timestamp_hour"], format="mixed", errors="coerce"
    )
    panel = panel.dropna(subset=["outflow_lag_168"])

    train = panel.loc[panel["timestamp_hour"] < pd.Timestamp("2026-09-01")].copy()
    validation = panel.loc[
        (panel["timestamp_hour"] >= pd.Timestamp("2026-09-01"))
        & (panel["timestamp_hour"] < pd.Timestamp("2026-10-01"))
    ].copy()

    logging.info(
        "Loaded %d evaluation rows: %d train, %d validation",
        len(panel),
        len(train),
        len(validation),
    )
    if train.empty or validation.empty:
        raise ValueError("Train or validation split is empty")
    return train, validation


def calculate_metrics(
    actual: pd.Series | np.ndarray,
    predicted: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, RMSE, and R2 for actual and predicted values."""
    actual_values = np.asarray(actual, dtype=np.float64)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    return {
        "MAE": float(mean_absolute_error(actual_values, predicted_values)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "R2": float(r2_score(actual_values, predicted_values)),
    }


def evaluate_seasonal_naive(
    validation: pd.DataFrame,
) -> list[dict[str, str | float]]:
    """Evaluate the 168-hour seasonal-naive baseline."""
    results: list[dict[str, str | float]] = []
    for target in TARGET_COLUMNS:
        lag_column = SEASONAL_LAG_COLUMNS[target]
        valid = validation.dropna(subset=[target, lag_column])
        metrics = calculate_metrics(valid[target], valid[lag_column])
        results.append(
            {
                "Model": "Seasonal_Naive_168h",
                "Target": target,
                **metrics,
            }
        )
    return results


def evaluate_linear_regression(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> list[dict[str, str | float]]:
    """Train and evaluate standardized linear-regression models per target."""
    results: list[dict[str, str | float]] = []

    for target in TARGET_COLUMNS:
        required_columns = FEATURE_COLUMNS + [target]
        train_valid = train.dropna(subset=required_columns)
        validation_valid = validation.dropna(subset=required_columns)
        if train_valid.empty or validation_valid.empty:
            raise ValueError(
                f"Train or validation data is empty for target {target}"
            )

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("linear_regression", LinearRegression()),
            ]
        )
        model.fit(
            train_valid.loc[:, FEATURE_COLUMNS],
            train_valid[target],
        )
        predictions = model.predict(validation_valid.loc[:, FEATURE_COLUMNS])

        if target in {"outflow", "inflow"}:
            predictions = np.clip(predictions, 0.0, None)

        metrics = calculate_metrics(validation_valid[target], predictions)
        results.append(
            {
                "Model": "Linear_Regression",
                "Target": target,
                **metrics,
            }
        )
        logging.info(
            "Finished Linear_Regression for %s using %d train rows",
            target,
            len(train_valid),
        )

    return results


def main() -> None:
    """Run baseline validation evaluation and save metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("Loading hourly station demand")
    train, validation = load_evaluation_data()

    results = evaluate_seasonal_naive(validation)
    results.extend(evaluate_linear_regression(train, validation))

    summary = pd.DataFrame(results).loc[
        :,
        ["Model", "Target", "MAE", "RMSE", "R2"],
    ]
    output_path = PROCESSED_DATA_DIR / "baseline_val_metrics.csv"
    summary.to_csv(output_path, index=False, float_format="%.6f")

    print("\nSeptember 2026 Validation Metrics")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSaved metrics to {output_path}")


if __name__ == "__main__":
    main()