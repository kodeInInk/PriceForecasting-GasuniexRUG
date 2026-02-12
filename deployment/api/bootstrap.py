"""
Bootstrap module for initial setup and daily data/model maintenance.

Ensures models exist and are up-to-date with latest data.
Called by cron job daily to maintain model freshness.
"""
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [BOOTSTRAP] - %(levelname)s - %(message)s",
)
logger = logging.getLogger("bootstrap")

# Add repo root to path for imports
REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from deployment.api.artifacts import (
    ensure_artifacts,
    retrain_and_save_daily_models,
    FileLock,
    artifacts_status,
    MODEL_DIR,
)


def bootstrap_models() -> dict:
    """
    Ensure models exist and are trained on latest data.
    
    Logic:
    1. Check if models exist; if so, skip training
    2. If missing, ensure initial training via ensure_artifacts
    
    This is called once on startup to ensure models are available.
    
    Returns:
        Status dict with model info
    """
    logger.info("Starting bootstrap...")
    
    try:
        status = artifacts_status(MODEL_DIR)
        
        if status.gp and status.hybrid:
            logger.info("Models already exist, skipping initial training")
            return {
                "status": "ok",
                "action": "skipped",
                "models": status,
            }
        
        logger.info("Models missing, running initial training...")
        ensure_artifacts(MODEL_DIR)
        status = artifacts_status(MODEL_DIR)
        
        logger.info("Bootstrap training complete")
        return {
            "status": "ok",
            "action": "trained",
            "models": status,
        }
        
    except Exception as e:
        logger.error(f"Bootstrap failed: {type(e).__name__}: {e}", exc_info=True)
        return {
            "status": "error",
            "error": str(e),
        }


def retrain_if_needed() -> dict:
    """
    Daily cron job: download latest data and retrain models.
    
    Called once per day to keep models up-to-date with new data.
    Uses file locking to prevent concurrent training.
    
    Returns:
        Status dict with retrain info
    """
    logger.info("Starting daily retrain job...")
    
    try:
        lock = MODEL_DIR / ".train.lock"
        
        # Try to acquire lock with timeout
        try:
            with FileLock(lock, timeout_s=3600):  # 1 hour timeout
                logger.info("Acquired training lock")
                status, metadata = retrain_and_save_daily_models(
                    model_dir=MODEL_DIR,
                    force_download=True  # Always download fresh data daily
                )
                
                logger.info(f"Retrain complete: {metadata}")
                return {
                    "status": "success",
                    "models": status,
                    "metadata": metadata,
                }
                
        except TimeoutError:
            logger.warning("Training already in progress, skipping retrain job")
            return {
                "status": "skipped",
                "reason": "Another training job in progress",
            }
    
    except Exception as e:
        logger.error(f"Retrain job failed: {type(e).__name__}: {e}", exc_info=True)
        return {
            "status": "error",
            "error": str(e),
        }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Bootstrap and retrain models")
    parser.add_argument(
        "mode",
        choices=["bootstrap", "retrain"],
        help="bootstrap: initial setup, retrain: daily update",
    )
    
    args = parser.parse_args()
    
    if args.mode == "bootstrap":
        result = bootstrap_models()
    else:
        result = retrain_if_needed()
    
    logger.info(f"Result: {result}")
    
    # Exit with error code if status is not ok
    if result.get("status") != "ok" and result.get("status") != "success" and result.get("status") != "skipped":
        sys.exit(1)
    
    sys.exit(0)
