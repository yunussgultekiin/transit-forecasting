# Transit Delay and Crowding Forecasting

Predicts bus arrival delay, passengers waiting at a stop and crowding level, served through a FastAPI backend and a React dashboard with SHAP-based explanations.

> Built for **Anadolu Hackathon 2026 (Case 2)**, where it placed **3rd**. The models are trained on a synthetic dataset that simulates bus operations in Sivas, Turkey.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Highlights

- **Unified endpoint.** `/api/predict` returns delay, crowd, crowding level and explanations in one response.
- **Two input modes.** Minimal stop input or a full feature payload.
- **Explainability.** SHAP-based explanation summaries and operational advice.
- **Dashboard.** React dashboard with a live map and status cards.

## Overview

This project predicts:

- bus arrival delay (minutes)
- passengers waiting at a stop
- crowding level (low / medium / high)

It includes a FastAPI backend, a React frontend, trained model artifacts and explainability outputs.

## Architecture

### Stack

- **Backend.** FastAPI and Pydantic
- **ML.** scikit-learn Pipeline, XGBoost and SHAP
- **Frontend.** React, TypeScript, Vite, Tailwind and Leaflet
- **Artifacts.** Trained model files, JSON reports and prediction CSVs

### System Diagram

```mermaid
flowchart TB
    subgraph Client
        UI[React Dashboard]
    end

    subgraph API
        FEAT[Feature Builder]
        PREP[Preprocess Pipeline]
        ARR[Arrival Delay Model]
        CROWD[Crowd Estimation Model]
        LEVEL[Crowding Level Model]
        EXPL[SHAP Explanation Service]
        PRED[Prediction Service]
    end

    UI -->|line_id, stop_id, event_time| FEAT
    FEAT --> PREP
    PREP --> ARR
    PREP --> CROWD
    PREP --> LEVEL
    ARR --> PRED
    CROWD --> PRED
    LEVEL --> PRED
    PREP --> EXPL
    EXPL --> PRED
    PRED -->|unified response| UI
```

### Unified Prediction Flow

1. The frontend submits `line_id`, `stop_id` and an optional `event_time` to `/api/predict`.
2. `PredictionService` builds the full feature set from the master preprocessed data and any live overrides.
3. Three pipelines run in parallel: arrival delay regression, crowd estimation regression and crowding level classification.
4. `ExplanationService` produces SHAP-based summaries and a concise advice sentence.
5. The API returns the prediction, next-arrival slots and an input snapshot for traceability in the UI.

### Runtime Confidence

The backend includes an internal confidence estimate (see `PredictionService`) derived from:

- weather severity penalty
- traffic level penalty
- headway pressure penalty

The final confidence is clipped to [0.1, 1.0]. The current unified API response does not include this score, but it can be exposed if needed.

## API

| Method | Route | Description |
|---|---|---|
| `POST` | `/api/predict` | Unified response (main endpoint) |
| `POST` | `/api/arrival/` | Legacy single-task endpoint |
| `POST` | `/api/crowd/` | Legacy single-task endpoint |
| `GET` | `/api/health` | Health check |

### Option A: Minimal Stop Input

Send only the stop context and optional live overrides. The backend constructs the full feature vector.

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "lineId": "L01",
    "stopId": "STP-L01-03",
    "eventTime": "2026-04-18T12:30:00Z",
    "liveOverrides": {
      "minutesToNextBus": 6,
      "departureDelayMin": 2.5,
      "trafficLevel": "moderate",
      "weatherCondition": "clear"
    }
  }'
```

### Option B: Full Feature Payload

Provide the complete `TransitPredictionFeatures` payload. This is useful for testing or offline runs. The OpenAPI example at `/api/docs` shows the full schema.

### Response Shape

```json
{
  "predictedDelayMin": 1.8,
  "predictedPassengersWaiting": 22.4,
  "predictedCrowdingLevel": "medium",
  "inputSnapshot": {
    "lineId": "L01",
    "stopId": "STP-L01-03",
    "eventTime": "2026-04-18T12:30:00Z",
    "hourOfDay": 12,
    "trafficLevel": "moderate",
    "weatherCondition": "clear",
    "temperatureC": 12,
    "precipitationMm": 0,
    "departureDelayMin": 2.5,
    "minutesToNextBus": 6,
    "avgOccupancyPct": 45
  },
  "nextArrivals": [
    {"clockLabel": "12:36", "etaLabel": "in 6 min"},
    {"clockLabel": "12:44", "etaLabel": "+8 min"}
  ],
  "explanations": [
    {
      "modelName": "arrival_delay",
      "modelLabel": "Arrival Delay",
      "title": "Delay drivers",
      "summary": "Traffic and headway pressure add a small delay.",
      "keyDrivers": [
        {"label": "Traffic level", "effect": "higher", "reason": "moderate", "value": "moderate"}
      ]
    }
  ],
  "metadata": {
    "timestamp": "2026-04-18T12:30:01Z",
    "requestId": "a0f4b0b6-76cf-4f45-a281-3b9fa7a0d7b7",
    "arrivalModelName": "arrival_delay",
    "crowdModelName": "crowd_estimation",
    "crowdingModelName": "crowding_level",
    "advice": "A small delay is expected on this route. 22 people waiting (medium crowding)."
  },
  "summary": {
    "delayStatus": "moderate",
    "crowdStatus": "moderate",
    "operationalNote": "Monitor the stop for moderate demand."
  }
}
```

### Notes

- The service warms the model and explanation components on startup.
- Legacy single-task endpoints are kept, but `/api/predict` is the main endpoint.

## Dataset

### Synthetic Data

The dataset simulates bus operations in Sivas, Turkey, in March 2025 and is used for both training and feature construction.

| File | Content |
|---|---|
| `data/preprocessed/bus_stops.csv` | Static stop metadata (62 stops, 5 lines) |
| `data/preprocessed/bus_trips.csv` | Per-trip context (13,440 trips) |
| `data/preprocessed/stop_arrivals.csv` | Per-stop arrivals (primary targets) |
| `data/preprocessed/passenger_flow.csv` | Aggregated stop crowd statistics |
| `data/preprocessed/weather_observations.csv` | Weather readings and risk factors |

| Statistic | Value |
|---|---:|
| Average arrival delay | 8.2 min |
| Stops delayed over 2 min | 66.3% |
| Average passengers waiting | 34.2 |
| Max passengers at a stop | 180 |

### Data Generation Logic

The dataset was generated with data science principles in mind. Values follow realistic ranges, constraints and correlations to mimic city bus operations:

- **Temporal patterns.** Time-of-day and day-of-week seasonality for traffic and demand.
- **Weather impact.** Precipitation and wind reduce speed and increase delays.
- **Network constraints.** Stop sequences, travel-time bounds and headway consistency.
- **Passenger dynamics.** Boarding and alighting counts track stop types and occupancy.
- **Noise modeling.** Controlled random variation around base signals for realism.

### Features

Training and inference are based on a merged dataset: `data/raw/master_preprocessed.csv`.

- 63 raw input features
- numeric and categorical preprocessing
- median imputation for numeric values
- most-frequent imputation and one-hot encoding for categorical values
- 159 transformed features after encoding

Feature groups include:

- temporal features (hour, day, rush periods, cyclic hour features)
- stop and route features (sequence, stop type, facilities, travel time)
- traffic and headway signals
- weather and road condition signals
- passenger flow aggregates
- engineered interactions (for example weather-speed and wind-precipitation)

## Models

The two main tasks, arrival delay and crowd estimation, use XGBoost regression with a shared preprocessing pipeline. Crowding level is a separate bonus classification task served by a logistic regression classifier.

Why XGBoost was selected:

- strong performance on heterogeneous tabular data
- handles nonlinear relationships and feature interactions well
- robust under mixed numeric and categorical transformed inputs
- works well with SHAP `TreeExplainer` for local explanations

Training design choices:

- chronological split (not random) to mimic a real forecasting flow
- `TimeSeriesSplit` cross-validation for hyperparameter search
- `RandomizedSearchCV` for efficient exploration of a broad parameter space
- objective `reg:squarederror`, eval metric `rmse`

### Training Configuration

| Setting | Value |
|---|---:|
| Rows | 4,478 |
| Columns | 69 |
| Duplicate rows | 0 |
| Train / test split | 3,806 / 672 (test size 0.15) |
| `random_state` | 2026 |
| CV folds | 5 |
| Random search iterations | 100 |

### Hyperparameter Search Space

The same search space is used for both models.

| Parameter | Values |
|---|---|
| `n_estimators` | 200, 300, 400, 500, 600 |
| `max_depth` | 3, 4, 5, 6 |
| `learning_rate` | 0.03, 0.05, 0.08, 0.10 |
| `subsample` | 0.7, 0.8, 0.9, 1.0 |
| `colsample_bytree` | 0.7, 0.8, 0.9, 1.0 |
| `min_child_weight` | 1, 3, 5, 7, 9 |
| `gamma` | 0.0, 0.1, 0.3, 0.5 |
| `reg_alpha` | 0.0, 0.01, 0.1, 0.5, 1.0 |
| `reg_lambda` | 1.0, 1.5, 2.0, 3.0, 5.0 |

## Results

| Metric | Arrival Delay | Crowd Estimation |
|---|---:|---:|
| Target | `delay_min` | `passengers_waiting` |
| CV optimization metric | `neg_mean_absolute_error` | `neg_root_mean_squared_error` |
| Best CV score | -0.8778 | -9.6929 |
| Test MAE | 0.6541 | 4.6036 |
| Test RMSE | 1.0926 | 6.6337 |
| Test R² | 0.9849 | 0.9042 |

### Best Parameters

Selected by `RandomizedSearchCV`.

| Parameter | Arrival Delay | Crowd Estimation |
|---|---:|---:|
| `n_estimators` | 400 | 600 |
| `max_depth` | 4 | 3 |
| `learning_rate` | 0.03 | 0.1 |
| `subsample` | 0.7 | 1.0 |
| `colsample_bytree` | 0.9 | 0.7 |
| `min_child_weight` | 7 | 5 |
| `gamma` | 0.0 | 0.0 |
| `reg_alpha` | 0.1 | 0.01 |
| `reg_lambda` | 1.5 | 1.5 |

### Residual Summary

| Statistic | Arrival Delay | Crowd Estimation |
|---|---:|---:|
| Mean | -0.1151 | -0.3687 |
| Std | 1.0865 | 6.6235 |
| Min | -10.5464 | -28.7920 |
| Max | 3.3046 | 31.1454 |

## Explainability

The backend produces SHAP-based local explanations for both tasks:

- top contributing features
- direction of impact (increases, decreases, neutral)
- user-friendly feature labels

The unified endpoint returns explanation summaries together with an operational advice sentence.

## Frontend

The UI is a single-page dashboard optimized for quick operational decisions:

- route and stop selection with live prediction refresh every 30 seconds
- info cards for delay, crowding, weather, traffic and next bus ETA
- map visualization of the selected line and boarding stop
- prediction summary card sourced from the explanation service

## Getting Started

### Docker Compose (Recommended)

The default runtime is Docker Compose:

- `frontend` is built from `app/` and served by Nginx on host port 8000.
- Nginx serves the React build and proxies `/api/*` requests to the backend service (`transit_backend:8000`).
- The backend runs FastAPI via Uvicorn inside the backend container.

```bash
git clone https://github.com/yunussgultekiin/transit-forecasting.git
cd transit-forecasting
docker compose up --build
```

| Service | URL |
|---|---|
| App | http://localhost:8000 |
| API docs | http://localhost:8000/api/docs |
| ReDoc | http://localhost:8000/api/redoc |

To stop the stack:

```bash
docker compose down
```

### Local Development

**Backend**

1. Create and activate a Python environment.
2. Install the dependencies:

   ```bash
   pip install -r server/requirements.txt
   ```

3. Start the API from the `server` directory:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. Open the docs at http://localhost:8000/api/docs.

**Frontend**

1. Install the dependencies:

   ```bash
   cd app
   npm install
   ```

2. Start the development server:

   ```bash
   npm run dev
   ```

### Retraining the Models

To rerun training and regenerate the artifacts, go to the server models directory and run:

```bash
python train_models.py
```

This updates:

- `artifacts/trained_models/*.joblib`
- `artifacts/*_results.json`
- `artifacts/predictions/*.csv`
- `artifacts/training_summary.json`

## Project Structure

```text
.
├── app/          frontend dashboard
├── server/       API, feature builder, model serving, explanation service
├── artifacts/    trained model files and evaluation outputs
├── data/         raw and processed inputs
└── notebooks/    EDA and preprocessing notebooks
```

## License

Released under the [MIT License](LICENSE).
