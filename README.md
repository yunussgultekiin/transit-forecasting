# Synapse-2-PREDICTIVE-TRANSIT

Predictive Transit system for Anadolu Hackathon 2026 (Case 2).

This project predicts:
- bus arrival delay (in minutes)
- stop crowd level as passengers waiting

It includes a FastAPI backend, a React frontend, trained model artifacts, and explainability outputs.

## Checkpoint 1 Alignment

This repository is configured for Checkpoint 1 scope:
- dual regression tasks (delay and crowd)
- required metrics (MAE for delay, RMSE for crowd)
- API output designed for operational decisions
- explainability with top feature contributions
- persisted prediction logs for auditability

## What The Database Is Used For

The SQLite database is used for prediction logging and audit trails.

It stores each prediction request/response in `prediction_logs`, including:
- request id and timestamp
- stop and line context
- predicted delay and predicted passengers waiting
- live override values used at inference time
- input snapshot and explanation output
- response metadata (confidence and advice)

Important: the database is not used as model training data or feature source at runtime. Features are built from the master preprocessed dataset file.

## Architecture

- Backend: FastAPI + SQLAlchemy + Pydantic
- ML: scikit-learn Pipeline + XGBoost regressors + SHAP
- Frontend: React + TypeScript + Vite + Tailwind + Leaflet
- Artifacts: trained model files, JSON reports, and test prediction CSVs

Main API routes:
- POST /api/predict (unified response with delay, crowd, confidence, summary, explanations)
- POST /api/arrival/
- POST /api/crowd/
- GET /api/health

## Data And Feature Strategy

Training and inference are based on a merged tabular dataset (`master_preprocessed.csv`).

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

## Model Choices And Why

Both tasks use XGBoost regression with a shared preprocessing pipeline.

Why XGBoost was selected:
- strong performance on heterogeneous tabular data
- handles nonlinear relationships and feature interactions well
- robust under mixed numeric/categorical transformed inputs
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

Confidence is estimated at inference time from:
- weather severity penalty
- traffic level penalty
- headway pressure penalty

Final confidence is clipped to [0.1, 1.0], then labeled as:
- high: >= 0.8
- medium: >= 0.6
- low: < 0.6

## Project Structure

- app: frontend dashboard
- server: API, feature builder, model serving, explanation service, database layer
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

1. Go to server models directory.
2. Run:

	python train_models.py

This updates:
- artifacts/trained_models/*.joblib
- artifacts/*_results.json
- artifacts/predictions/*.csv
- artifacts/training_summary.json

## Notes

- The service initializes database tables at startup.
- The service also warms model and explanation components on startup.
- Legacy single-task endpoints are kept, but `/api/predict` is the main endpoint.
