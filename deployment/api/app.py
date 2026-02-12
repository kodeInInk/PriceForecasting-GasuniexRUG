from datetime import UTC, datetime
import math
import io
import os
from pathlib import Path
import traceback
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from deployment.api.predictors import (
    DailyConfig,
    ModelName,
    predict_gp,
    predict_hybrid,
    predict_lstm,
)
from deployment.api.artifacts import artifacts_status, ensure_artifacts
import pdb

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models")).resolve()

app = FastAPI(
    title="Gasunie 'n' RUG Forecast API",
    description="Forecasting electricity prices(GP / Hybrid)",
)

# Add CORS middleware to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Health check endpoint aka ping (also lists available models)
@app.get("/health")
def health() -> dict[str, Any]:
    st = artifacts_status()
    return {
        "ok": True,
        "model_dir": str(MODEL_DIR),
        "models_present": {
            "gp": st.gp,
            "hybrid": st.hybrid,
            "lstm": st.lstm,
        },
    }


@app.get("/forecast")
def forecast(
    model: ModelName = Query("gp", description="gp | hybrid"),
    config: DailyConfig = Query("prod", description="Daily config (GP/Hybrid): prod"),
) -> dict[str, Any]:
    try:
        print(f"Received forecast request: model={model}, config={config}")
        ensure_artifacts()
        if model == "gp":
            response = predict_gp(MODEL_DIR, config=config)
        elif model == "hybrid":
            print("Predicting with hybrid model")
            response = predict_hybrid(MODEL_DIR, config=config)
        elif model == "lstm":
            response = predict_lstm(MODEL_DIR)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
        return {
            "model": response.model,
            "generated_at": response.generated_at,
            "predictions": [
                {"timestamp": ts, "price_eur_mwh": v}
                for ts, v in zip(response.timestamps, response.prices_eur_mwh)
            ],
            "meta": response.meta,
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except (KeyError, TypeError, ValueError, RuntimeError) as e:
        raise e
        print(e.__class__.__name__, str(e))
        raise HTTPException(status_code=500, detail=str(e))



@app.get("/forecast.png")
def forecast_png(
    model: ModelName = Query("gp"),
    config: DailyConfig = Query("prod"),
) -> Response:
    try:
        #literally same stuff as in forecast endpoint
        ensure_artifacts()

        if model == "gp":
            prediction = predict_gp(MODEL_DIR, config=config)
        elif model == "hybrid":
            prediction = predict_hybrid(MODEL_DIR, config=config)
        elif model == "lstm":
            prediction = predict_lstm(MODEL_DIR)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

        datetimes = []
        for timestamps in prediction.timestamps:
            datetime = datetime.fromisoformat(timestamps.replace("Z", "+00:00"))
            if datetime.tzinfo is None:
                datetime = datetime.replace(tzinfo=UTC)
            datetimes.append(datetime.astimezone(AMS))

        prices = [float(v) for v in prediction.prices_eur_mwh]

        std = None
        if isinstance(prediction.meta, dict) and isinstance(prediction.meta.get("std"), list) and len(prediction.meta["std"]) == len(prices):
            std = [float(v) for v in prediction.meta["std"]]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(datetimes, prices, marker="o", markersize=2)

        if std is not None:
            lower = [price - s for price, s in zip(prices, std)]
            upper = [price + s for price, s in zip(prices, std)]
            ax.fill_between(datetimes, lower, upper, alpha=0.2)

        ax.set_title(f"{prediction.model} forecast")
        ax.set_ylabel("EUR/MWh")
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160)
        plt.close(fig)

        return Response(content=buf.getvalue(), media_type="image/png")

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# uvicorn deployment.api.app:app --host 0.0.0.0 --port 8090 --reload
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8090)
