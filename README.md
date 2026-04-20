# Synapse-2-PREDICTIVE-TRANSIT

Predictive Transit system for Anadolu Hackathon 2026 (Case 2).

This project predicts:
- bus arrival delay (minutes)
- passengers waiting at a stop
- crowding level (low / medium / high)

It includes a FastAPI backend, a React frontend, trained model artifacts, and explainability outputs.

## Highlights

- Unified `/api/predict` endpoint with delay, crowd, crowding level, and explanations
- Two input modes: minimal stop input or full feature payload
- SHAP-based explanation summaries and operational advice
- React dashboard with live map and status cards

## Architecture And Stack

- Backend: FastAPI + Pydantic
- ML: scikit-learn Pipeline + XGBoost + SHAP
- Frontend: React + TypeScript + Vite + Tailwind + Leaflet
- Artifacts: trained model files, JSON reports, and prediction CSVs

Main API routes:
- POST /api/predict (unified response)
- POST /api/arrival/
- POST /api/crowd/
- GET /api/health

## System Diagram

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

## Unified Prediction Flow

1. The frontend submits `line_id`, `stop_id`, and optional `event_time` to `/api/predict`.
2. `PredictionService` builds the full feature set from the master preprocessed data and any live overrides.
3. Three pipelines run in parallel: arrival delay regression, crowd estimation regression, and crowding level classification.
4. `ExplanationService` produces SHAP-based summaries and a concise advice sentence.
5. The API returns the prediction, next-arrival slots, and an input snapshot for traceability in the UI.

## API Usage

### Option A: Minimal Stop Input

Send only the stop context and optional live overrides. The backend will construct the full feature vector.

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

Provide the complete `TransitPredictionFeatures` payload. This is useful for testing or offline runs.
The OpenAPI example shows the full schema at `/api/docs`.

### Response Shape (Unified)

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

## Data And Feature Strategy

Training and inference are based on a merged dataset: `data/raw/master_preprocessed.csv`.

Feature strategy:
- 63 raw input features
- numeric + categorical preprocessing
- median imputation for numeric values
- most-frequent imputation + one-hot encoding for categorical values
- 159 transformed features after encoding

Feature groups include:
- temporal features (hour, day, rush periods, cyclic hour features)
- stop and route features (sequence, stop type, facilities, travel time)
- traffic and headway signals
- weather and road condition signals
- passenger flow aggregates
- engineered interactions (for example weather-speed and wind-precipitation)

## Dataset Summary (Synthetic)

The dataset simulates Sivas, Turkey bus operations in March 2025 and is used for both training and feature construction.

Key files:
- data/preprocessed/bus_stops.csv: static stop metadata (62 stops, 5 lines)
- data/preprocessed/bus_trips.csv: per-trip context (13,440 trips)
- data/preprocessed/stop_arrivals.csv: per-stop arrivals (primary targets)
- data/preprocessed/passenger_flow.csv: aggregated stop crowd statistics
- data/preprocessed/weather_observations.csv: weather readings and risk factors

Key statistics:
- Average arrival delay: 8.2 min
- Stops delayed over 2 min: 66.3%
- Average passengers waiting: 34.2
- Max passengers at a stop: 180

## Dummy Data Generation Logic

The dataset is synthetic and was generated with data science principles in mind. The values follow realistic ranges,
constraints, and correlations to mimic city bus operations.

Highlights of the generation logic:
- Temporal patterns: time-of-day and day-of-week seasonality for traffic and demand
- Weather impact: precipitation and wind reduce speed and increase delays
- Network constraints: stop sequences, travel-time bounds, and headway consistency
- Passenger dynamics: boarding and alighting counts track stop types and occupancy
- Noise modeling: controlled random variation around base signals for realism

## Model Choices And Why

Both tasks use XGBoost regression with a shared preprocessing pipeline.

Why XGBoost was selected:
- strong performance on heterogeneous tabular data
- handles nonlinear relationships and feature interactions well
- robust under mixed numeric and categorical transformed inputs
- works well with SHAP TreeExplainer for local explanations

Training design choices:
- chronological split (not random) to mimic real forecasting flow
- TimeSeriesSplit cross-validation for hyperparameter search
- RandomizedSearchCV for efficient exploration of a broad parameter space
- objective: reg:squarederror, eval metric: rmse

Global training configuration:
- rows: 4,478
- columns: 69
- duplicate rows: 0
- train/test split: 3,806 / 672 (test size 0.15)
- random_state: 2026
- CV folds: 5
- random search iterations: 100

Hyperparameter search space (both models):
- n_estimators: [200, 300, 400, 500, 600]
- max_depth: [3, 4, 5, 6]
- learning_rate: [0.03, 0.05, 0.08, 0.10]
- subsample: [0.7, 0.8, 0.9, 1.0]
- colsample_bytree: [0.7, 0.8, 0.9, 1.0]
- min_child_weight: [1, 3, 5, 7, 9]
- gamma: [0.0, 0.1, 0.3, 0.5]
- reg_alpha: [0.0, 0.01, 0.1, 0.5, 1.0]
- reg_lambda: [1.0, 1.5, 2.0, 3.0, 5.0]

## Model Results (Important Scores)

### 1) Arrival Delay Model

- Task: predict `delay_min`
- Primary optimization metric: neg_mean_absolute_error (CV)
- Best CV score: -0.8777957452098288
- Test MAE: 0.6540794630253609
- Test RMSE: 1.0925943373398896
- Test R2: 0.9849158144751329

Best parameters selected by RandomizedSearchCV:
- subsample: 0.7
- reg_lambda: 1.5
- reg_alpha: 0.1
- n_estimators: 400
- min_child_weight: 7
- max_depth: 4
- learning_rate: 0.03
- gamma: 0.0
- colsample_bytree: 0.9

Residual summary:
- mean: -0.11514964744828401
- std: 1.0865095235108289
- min: -10.54642105102539
- max: 3.3046371459960966

### 2) Crowd Estimation Model

- Task: predict `passengers_waiting`
- Primary optimization metric: neg_root_mean_squared_error (CV)
- Best CV score: -9.69288673400879
- Test MAE: 4.603580382963021
- Test RMSE: 6.633723480200302
- Test R2: 0.9042183600427237

Best parameters selected by RandomizedSearchCV:
- subsample: 1.0
- reg_lambda: 1.5
- reg_alpha: 0.01
- n_estimators: 600
- min_child_weight: 5
- max_depth: 3
- learning_rate: 0.1
- gamma: 0.0
- colsample_bytree: 0.7

Residual summary:
- mean: -0.36866858991838636
- std: 6.623471195873686
- min: -28.7919921875
- max: 31.145431518554688

## Explainability

The backend produces SHAP-based local explanations for both tasks:
- top contributing features
- direction of impact (increases, decreases, neutral)
- user-friendly feature labels

The unified endpoint returns explanation summaries plus an operational advice sentence.

## Runtime Confidence Design

The backend includes an internal confidence estimate (see `PredictionService`) derived from:
- weather severity penalty
- traffic level penalty
- headway pressure penalty

Final confidence is clipped to [0.1, 1.0]. The current unified API response does not include
this score, but it can be exposed if needed.

## Frontend Experience

The UI is a single-page dashboard optimized for quick operational decisions:
- Route and stop selection with live prediction refresh every 30 seconds
- Info cards for delay, crowding, weather, traffic, and next bus ETA
- Map visualization of the selected line and boarding stop
- Prediction summary card sourced from the explanation service

## Project Structure

- app: frontend dashboard
- server: API, feature builder, model serving, explanation service
- artifacts: trained model files and evaluation outputs
- data: raw and processed inputs
- notebooks: EDA and preprocessing notebooks

## How To Run

### Recommended: Docker Compose (with Nginx)

The default runtime is Docker Compose.

- `frontend` is built from `app/` and served by Nginx on host port 8000.
- Nginx serves the React build and proxies `/api/*` requests to the backend service (`transit_backend:8000`).
- Backend runs FastAPI via Uvicorn inside the backend container.

Run from project root:

		docker compose up --build

Access:

- App: http://localhost:8000
- API docs via Nginx: http://localhost:8000/api/docs
- ReDoc via Nginx: http://localhost:8000/api/redoc

Stop:

		docker compose down

### Optional: Local Development (without Compose)

#### Backend

1. Create and activate a Python environment.
2. Install dependencies:

		pip install -r server/requirements.txt

3. Start API from the server directory:

		uvicorn main:app --host 0.0.0.0 --port 8000 --reload

4. Open docs:

		http://localhost:8000/api/docs

#### Frontend

1. Install dependencies:

		cd app
		npm install

2. Start development server:

		npm run dev

## Training Models Again

To rerun training and regenerate artifacts:

1. Go to the server models directory.
2. Run:

		python train_models.py

This updates:
- artifacts/trained_models/*.joblib
- artifacts/*_results.json
- artifacts/predictions/*.csv
- artifacts/training_summary.json

## Notes

- The service warms model and explanation components on startup.
- Legacy single-task endpoints are kept, but `/api/predict` is the main endpoint.
