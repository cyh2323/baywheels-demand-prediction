# 🚲 Bike-Sharing Station Demand Forecasting with Station2Vec & Hybrid Ensemble

## 1. Project Overview & Goal
The biggest challenge in operating a bike-sharing system is running out of bikes (stock-outs) or running out of empty docks (overflow) during rush hours. Instead of looking only at a station's past numbers, this project teaches AI the **functional role of each station in the city's transit network** (e.g., commuter origin, transit hub, residential area). Using this spatial context, our models predict next-hour **departures (`outflow`)**, **arrivals (`inflow`)**, and **net bike change (`net_flow`)** to help operations teams rebalance bikes before shortages happen.

---

## 2. Leakage-Free Time-Series Split
To ensure a fair test and prevent any future data from leaking into training, we strictly split the dataset chronologically:

* **Train Set (`Before Sept 1, 2026`):** Used to train models, fit feature scalers, and learn `Station2Vec` embeddings.
* **Validation Set (`Sept 1 – Sept 30, 2026`):** Used to test feature impact (ablation studies) and tune hyperparameters.
* **Sealed Test Set (`Oct 1, 2026 onward`):** Held out until the very end for a single, unbiased evaluation and rebalancing simulation.

---

## 3. Core Methodology (3-Track Architecture)

### Track A: Spatial Representation Learning (`Station2Vec`)
* **Station "Personality Profiles" (16D Embeddings):** Inspired by Word2Vec in natural language processing, we treated rider trip sequences as sentences. Stations that share similar origin-destination patterns receive similar 16-dimensional vectors (`emb_0` to `emb_15`).
* **Functional Clustering:** We applied K-Means clustering to these embeddings to group stations by their real-world role (`station_cluster`).

### Track B: Gradient Boosted Trees (`XGBoost + Station2Vec`)
* Combines historical demand lags (`1h, 2h, 3h, 24h, 168h`), rolling averages, weather (temperature, rain, wind), calendar/semester indicators, and `Station2Vec` features.
* **Validation Findings (Sept 2026):** Adding `Station2Vec` improved $R^2$ across all targets (boosting `net_flow` $R^2$ from `0.3142` to `0.3377`), and **5 of the top 15 most important features** for `net_flow` came directly from `Station2Vec`.

### Track C: Sequence Deep Learning (`PyTorch LSTM + Station2Vec`) & Ensemble
* **Hybrid Fusion Architecture:** An LSTM encoder reads the past 24 hours of dynamic weather and demand trends, then combines that summary with static station traits (dock capacity + 16D `Station2Vec` profile) to predict all three targets simultaneously.
* **Data Integrity Safeguards:** Encoded hour and day-of-week using cyclical `sin`/`cos` transforms (so 11 PM and midnight sit next to each other) and enforced strict **1-hour continuity checks** (`np.diff == 1h`) so missing timestamps never corrupt a 24-hour window.
* **50/50 Heterogeneous Ensemble:** Averages predictions from **XGBoost** (great at sharp conditional rules) and **LSTM** (great at smooth 24-hour momentum) to cancel out individual model errors.

---

## 4. Final Sealed Test Results (October 2026)

All models were evaluated on the exact same aligned October test rows:

| Target | Model | MAE ↓ | RMSE ↓ | $R^2$ ↑ | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **outflow** | Seasonal Naive (168h) | 0.8960 | 1.8681 | 0.4466 | Baseline |
| | Linear Regression | 0.7857 | 1.4852 | 0.6502 | Linear baseline |
| | XGBoost + Station2Vec | 0.7155 | 1.3480 | 0.7118 | Strong tree performance |
| | LSTM + Station2Vec | 0.7031 | 1.3403 | 0.7151 | Best single model |
| | **Ensemble (XGB + LSTM)** | **0.6990** | **1.3163** | **0.7252** | **Best overall (+62.4% $R^2$ vs. Naive)** |
| **inflow** | Seasonal Naive (168h) | 0.8652 | 1.8568 | 0.4803 | Baseline |
| | Linear Regression | 0.7758 | 1.4895 | 0.6656 | Linear baseline |
| | XGBoost + Station2Vec | 0.7133 | 1.3572 | 0.7224 | Best single model |
| | LSTM + Station2Vec | 0.7234 | 1.3700 | 0.7171 | Strong sequence capture |
| | **Ensemble (XGB + LSTM)** | **0.7085** | **1.3375** | **0.7303** | **Best overall ($R^2 > 0.73$)** |
| **net_flow** | Seasonal Naive (168h) | 1.1359 | 2.1993 | -0.2239 | Worse than predicting mean |
| | Linear Regression | 0.9234 | 1.7571 | 0.2188 | Linear baseline |
| | XGBoost + Station2Vec | 0.8352 | 1.6163 | 0.3390 | Spatial lift |
| | LSTM + Station2Vec | 0.8575 | 1.6137 | 0.3411 | Best single model |
| | **Ensemble (XGB + LSTM)** | **0.8299** | **1.5882** | **0.3618** | **Best overall (+65.3% $R^2$ vs. Linear)** |

---

## 5. Operational Rebalancing Simulation & Business Impact
* **Morning Rush Depletion Detection (`Precision@20 = 0.85`):**
  * During weekday morning rush hours (`07:00–09:00`), operations teams have limited trucks and need to know which stations will run out of bikes fastest (most negative `net_flow`).
  * Across October weekdays, **XGBoost, LSTM, and the Ensemble all achieved `Precision@20 = 0.85` — accurately identifying 17 out of the top 20 highest-risk stations.**
* **Practical Deployment Takeaway:**
  * Even though exact hourly `net_flow` counts are noisy ($R^2 = 0.36$), the models rank relative depletion risk with **85% accuracy**, making them immediately actionable for morning dispatch routing.
  * Use the **XGB + LSTM Ensemble** for high-precision hourly volume planning, and deploy **XGBoost + Station2Vec** alone when fast, lightweight inference is needed for top-K dispatch ranking.

---

## 6. Repository Structure & How to Run
* `src/train_lstm.py`: Trains the hybrid PyTorch LSTM model with cyclical encoding and 1-hour continuity filtering (`lstm_model.pt`).
* `src/evaluate_test.py`: Evaluates all 5 models on the sealed October test set (`final_test_metrics.csv`) and runs the morning rush `Precision@20` simulation (`rebalancing_simulation.csv`).
* `notebooks/04_feature_importance.ipynb`: Feature importance plots and `Station2Vec` ablation study.

```bash
# 1. Train the PyTorch LSTM model
python -m src.train_lstm

# 2. Run final October benchmark & rebalancing simulation
python -m src.evaluate_test