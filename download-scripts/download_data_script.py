import gdown

from pathlib import Path
import zipfile

CURRENT_DIR = Path(__file__).resolve().parent


def download_data_zip(url: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "archive.zip"

    gdown.cached_download(url, output_path)

    with zipfile.ZipFile(output_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)

    output_path.unlink()


if __name__ == "__main__":
    download_data_zip(
        "https://drive.google.com/uc?id=1zIaMRiu0w62tMxumjTfN1Kv4T9_px2qv",
        CURRENT_DIR.parent / "data",
    )  # NED
    download_data_zip(
        "https://drive.google.com/uc?id=1ylwZkzGCBUfF21VjFgy5aMeyOoch83W4",
        CURRENT_DIR.parent / "data",
    )  # ENTSOE
    # download_data_zip(
    #     "https://drive.google.com/uc?id=1Fqmsf7wMOBI3p9SOSXSHd5bKZ6fAmoex",
    #     CURRENT_DIR.parent / "data",
    # )  # KNMI weather
    download_data_zip(
        "https://drive.google.com/uc?id=1odIlYAXdJGUmmrB4nBHCOrd2keBCdcv1",
        CURRENT_DIR.parent / "data",
    )  # Forecast Renewable Production
