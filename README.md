# price-forecasting

Collaboration between Gasunie and a team of RUG students to create an algorithm to forecast day-ahead electricity prices in the Netherlands.



# Frontend & API Setup Guide


## Manual Setup

### Start API Server (Backend)
```bash
cd /Users/sara/Desktop/gasunie-electricity-project
.venv/bin/python -m uvicorn deployment.api.app:app --host 127.0.0.1 --port 8090
```

### Start Frontend (in another terminal)
```bash
cd /Users/sara/Desktop/gasunie-electricity-project/frontend
python3 -m http.server 4224
```

Then open: **http://localhost:4224**

## Verify Endpoints

### Health Check
```bash
curl http://localhost:8090/health
```

Response:
```json
{
  "ok": true,
  "model_dir": "/Users/sara/Desktop/gasunie-electricity-project/models",
  "models_present": {
    "gp": true,
    "hybrid": true,
    "lstm": false
  }
}
```

### Model Info (Training Metadata)
```bash
curl http://localhost:8090/model-info
```

Response:
```json
{
  "ok": true,
  "trained_at": "2026-01-29T00:43:59.578932+00:00",
  "duration_seconds": 0.904963,
  "model_dir": "/path/to/models",
  "stats": {
    "n_samples": 366,
    "n_train": 292,
    "n_test": 74,
    "n_features": 149,
    "n_outputs": 24
  }
}
```

### GP Forecast
```bash
curl "http://localhost:8090/forecast?model=gp&config=prod"
```

### Hybrid Forecast
```bash
curl "http://localhost:8090/forecast?model=hybrid&config=prod"
```

## Frontend Features

- **Model Selection**: Choose between GP or Hybrid (GP+SVM)
- **Forecast Visualization**: View price predictions in a chart
- **Health Check**: Verify API connection


### Forecast Parameters
- `model`: `gp`, `hybrid`,
- `config`: `prod` (for GP/Hybrid only) - `low` and `std` to be coming soon

### Models Not Training
- Check `/models` directory for `.pkl` files
- Models auto-train on first forecast if missing
- Manual retrain: Call `/forecast` endpoint with missing model

## Architecture

```
Frontend (localhost:3000)
    ↓
JavaScript (app.js)
    ↓
API Calls (localhost:8090)
    ↓
FastAPI Server
    ↓
Python Models (GP, Hybrid)
    ↓
Production Data & Prices
```




# Docker Deployment

## Quick Start

Build and start all services:
```bash
docker compose up --build
```

Once the image has been built, it can be respinned via:
```bash
docker compose up
```

### API

## Training History & Rollout Strategy

### Model Metadata

Every time models are trained/retrained, metadata is saved to:
- **`models/model_metadata.json`** - Current model training details
- **`logs/training_history.log`** - Complete training history (JSON lines)

Metadata includes:
- Training timestamp
- Training duration
- Number of samples/features
- Data statistics

### View Training History

```bash
# View last 10 training events
python view_training_history.py

# View all training events
python view_training_history.py --all

# View current model metadata
python view_training_history.py --current
```

### Inside Docker Container

```bash
# View current model metadata
docker compose exec api cat /app/models/model_metadata.json | python -m json.tool

# View training history
docker compose exec api cat /app/logs/training_history.log

# View scheduler cron logs
docker compose exec scheduler tail -f /var/log/cron/cron.log
```

### Log Files

- `logs/training_history.log` - Model training events (one JSON per line)
- `logs/service.log` - API service logs
- `/var/log/cron/cron.log` - Scheduler cron execution logs (inside container)

### Rollout Process

1. **Scheduler runs daily at 09:10** (configurable in `deployment/scheduler/crontab`)
2. Downloads latest data from NED and ENTSOE sources
3. Trains new models with updated data
4. Saves models with metadata and timestamp
5. Logs training event to history
6. API automatically uses new models on next request

No API restart required - models are loaded on-demand.

