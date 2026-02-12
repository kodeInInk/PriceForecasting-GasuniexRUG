import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from requests import Session

from src.utils.api_constants import KNMI_API_URL, HEADERS_KNMI

# Closely based on KNMI data download script example: https://developer.dataplatform.knmi.nl/open-data-api#example-full-dataset

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(os.environ.get("LOG_LEVEL", logging.INFO))


def download_dataset_file(
    session: Session,
    base_url: str,
    dataset_name: str,
    dataset_version: str,
    filename: str,
    directory: str,
    overwrite: bool,
) -> tuple[bool, str]:
    # if a file from this dataset already exists, skip downloading it.
    file_path = Path(directory, filename).resolve()
    if not overwrite and file_path.exists():
        logger.info(f"Dataset file '{filename}' was already downloaded.")
        return True, filename

    endpoint = f"{base_url}/datasets/{dataset_name}/versions/{dataset_version}/files/{filename}/url"
    get_file_response = session.get(endpoint)

    # retrieve download URL for dataset file
    if get_file_response.status_code != 200:
        logger.warning(f"Unable to get file: {filename}")
        logger.warning(get_file_response.content)
        return False, filename

    # use download URL to GET dataset file. We don't need to set the 'Authorization' header.
    # The presigned download URL already has permissions to GET the file contents.
    download_url = get_file_response.json().get("temporaryDownloadUrl")
    return download_file_from_temporary_download_url(download_url, directory, filename)


def download_file_from_temporary_download_url(download_url, directory, filename):
    try:
        with requests.get(download_url, stream=True) as r:
            r.raise_for_status()
            with open(f"{directory}/{filename}", "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
    except Exception:
        logger.exception("Unable to download file using download URL")
        return False, filename

    logger.info(f"Downloaded dataset file '{filename}'")
    return True, filename


def list_dataset_files(
    session: Session,
    base_url: str,
    dataset_name: str,
    dataset_version: str,
    params: dict[str, str],
) -> tuple[list[str], dict[str, Any]]:
    logger.info(f"Retrieve dataset files with query params: {params}")

    list_files_endpoint = (
        f"{base_url}/datasets/{dataset_name}/versions/{dataset_version}/files"
    )
    list_files_response = session.get(list_files_endpoint, params=params)
    if list_files_response.status_code != 200:
        raise Exception(
            f"Unable to list initial dataset files encountered status code: {list_files_response.status_code}"
        )

    try:
        list_files_response_json = list_files_response.json()
        dataset_files = list_files_response_json.get("files")
        dataset_filenames = list(map(lambda x: x.get("filename"), dataset_files))
        return dataset_filenames, list_files_response_json
    except Exception as e:
        logger.exception(e)
        raise Exception(e)


def get_max_worker_count(filesizes):
    size_for_threading = 10_000_000  # 10 MB
    average = sum(filesizes) / len(filesizes) if len(filesizes) > 0 else 0
    # to prevent downloading multiple half files in case of a network failure with big files
    if average > size_for_threading:
        threads = 1
    else:
        threads = 10
    return threads


async def download_knmi_data(
    dataset_name: str,
    dataset_version: str,
    download_path: Path,
    overwrite: bool = False,
    start_code: str = "hourly-observations-validated-2022",
    end_code: str = "hourly-observations-validated-2026",
):
    # which dataset to pull

    base_url = KNMI_API_URL

    # ensure download directory actually exists
    download_path.mkdir(parents=True, exist_ok=True)

    # ensure to send the API key with every HTTP request
    session = requests.Session()
    session.headers.update(HEADERS_KNMI)

    filenames = []
    max_keys = 500
    next_page_token = None
    file_sizes = []

    # Use the API to get a list of all dataset filenames (may be paginated)
    while True:
        # Retrieve dataset files after given filename
        dataset_filenames, response_json = list_dataset_files(
            session,
            base_url,
            dataset_name,
            dataset_version,
            {
                "maxKeys": f"{max_keys}",
                "nextPageToken": next_page_token,
                "begin": start_code,
                "end": end_code,
                "orderBy": "filename",
            },
        )
        logger.info(
            f"Retrieved {len(filenames)} dataset file names, last file: {filenames[-1] if filenames else 'N/A'}"
        )
        # file sizes are useful so we know how many threads we can safely spawn
        file_sizes.extend(file["size"] for file in response_json.get("files"))

        # Accumulate filenames
        filenames += dataset_filenames

        # Pagination
        next_page_token = response_json.get("nextPageToken")
        if not next_page_token:
            logger.info("Retrieved names of all dataset files")
            break

    logger.info(f"Number of files to download: {len(filenames)}")

    worker_count = get_max_worker_count(file_sizes)
    loop = asyncio.get_event_loop()

    # Allow up to N separate threads to download dataset files concurrently
    executor = ThreadPoolExecutor(max_workers=worker_count)
    futures = []

    if not download_path.exists():
        os.mkdir(download_path)

    # Create tasks that download the dataset files
    for dataset_filename in filenames:
        future = loop.run_in_executor(
            executor,
            download_dataset_file,
            session,
            base_url,
            dataset_name,
            dataset_version,
            dataset_filename,
            download_path,
            overwrite,
        )
        futures.append(future)

    # Wait for all tasks to complete and gather the results
    future_results = await asyncio.gather(*futures)
    logger.info(f"Finished '{dataset_name}' dataset download")

    # Gather failures (if any)
    failed_downloads = [x for x in future_results if not x[0]]
    successful_downloads = [x for x in future_results if x[0]]

    logger.info(
        f"Download summary: {len(successful_downloads)} ok / {len(failed_downloads)} failed"
    )

    if len(failed_downloads) > 0:
        logger.warning("Failed to download the following dataset files:")
        logger.warning(list(map(lambda x: x[1], failed_downloads)))


async def download_knmi_data_files(dataset_name, files: list, download_path):
    base_url = KNMI_API_URL

    # ensure download directory actually exists
    download_path.mkdir(parents=True, exist_ok=True)

    # ensure to send the API key with every HTTP request
    session = requests.Session()
    session.headers.update(HEADERS_KNMI)

    for f in files:
        download_dataset_file(
            session,
            base_url,
            dataset_name,
            dataset_version="1.0",
            filename=f,
            directory=download_path,
            overwrite=True,
        )
