import sys
from pathlib import Path

# Ensure the project root (parent of the download-scripts folder) is on sys.path so "src" can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.weather_api import download_knmi_data
import asyncio


if __name__ == "__main__":
    asyncio.run(
        download_knmi_data(
            dataset_name="hourly-in-situ-meteorological-observations-validated",
            dataset_version="1.0",
            download_path=Path("../data/KNMI_DATA"),
            overwrite=False,
            start_code="hourly-observations-validated-2015",
            end_code="hourly-observations-validated-2026",
        )
    )
