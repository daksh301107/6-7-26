# DiaDetect AI

Diabetes risk screening tool. FastAPI backend with a LightGBM model and SHAP explanations, static HTML frontend.

## Run everything with one command (Docker)

Requirements: Docker and Docker Compose installed.

1. Put `final.csv` (your training data) in this folder, next to `app.py`.
2. Run:

```
docker compose up --build
```

3. Open the app at `http://localhost:8080`
4. The backend API is at `http://localhost:8000` (check `http://localhost:8000/health`)

First run will take a minute or two while it trains the model. After that it's cached and starts instantly on future runs.

To stop:

```
docker compose down
```

To force a full retrain (for example, after updating final.csv), remove the cached volume first:

```
docker compose down -v
docker compose up --build
```

## Run without Docker (manual setup)

1. Install dependencies:

```
pip install -r requirements.txt
```

2. Put `final.csv` in this folder.
3. Start the backend:

```
python app.py
```

4. Open `index.html` directly in a browser, or serve it:

```
python -m http.server 8080
```

Then visit `http://localhost:8080`.

## Endpoints

- `POST /predict` - submit patient data, get a risk probability plus per-patient SHAP explanations
- `GET /health` - check if the model is loaded and ready
- `GET /metrics` - accuracy, precision, recall, F1, ROC-AUC, and confusion matrix from the held-out test set
- `GET /schema` - the expected input feature list and constraints

## Notes

- This is a screening tool, not a diagnostic one. It's tuned toward catching more at-risk cases (higher recall), which means it will also flag some people who are not actually at risk (lower precision). See the disclaimer shown next to the risk score in the app.
- If you change the training data schema, delete `lgb_behavioral_model.pkl`, `lgb_behavioral_scaler.pkl`, `lgb_behavioral_explainer.pkl`, and `lgb_behavioral_metrics.json` so the app retrains from scratch.
