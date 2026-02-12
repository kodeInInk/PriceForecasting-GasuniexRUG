from datetime import date, timedelta, datetime
from pathlib import Path
from src.utils.api_constants import *
import os
import requests
from bs4 import BeautifulSoup

DATA_DIR = Path(__file__).parent.parent.parent / "data"

TYPE_PATH = {
    "FossilHardCoal": "COAL",
    "FossilGasPower": "GAS",
    "WastePower": "TRASH",
    "WindOffshoreC": "WIND_SEA",
    "Wind": "WIND_LAND",
    "BiomassPower": "BIOMASS",
    "OtherPower": "OTHER",
    "WKK Total": "COGENERATION",
    "Solar": "SOLAR",
    "Nuclear": "NUCLEAR",
}

TYPE_FILE = {
    "FossilHardCoal": "steenkool",
    "FossilGasPower": "aardgas",
    "WastePower": "afval",
    "WindOffshoreC": "zeewind",
    "Wind": "wind",
    "BiomassPower": "biomassa",
    "OtherPower": "overig",
    "Solar": "zon",
    "Nuclear": "kernenergie",
    "WKK Total": "wkk",
}


def download_production_data(from_date: date, to_date: date) -> None:

    for type in [
        "BiomassPower",
        "OtherPower",
        "Wind",
        "Solar",
        "FossilHardCoal",
        "FossilGasPower",
        "Nuclear",
        "WastePower",
        "Solar",
        "WindOffshoreC",
        "WKK Total",
    ]:

        # Pagination
        responses = []
        page = 1
        while True:
            params = {
                "point": POINT["NEDERLAND"],
                "type": TYPE[type],
                "page": page,
                "granularity": GRANULARITY["HOUR"],
                "granularitytimezone": GRANULARITY_TIME_ZONE["UTC"],
                "classification": CLASSIFICATION["CURRENT"],
                "activity": ACTIVITY["PROVIDING"],
                "validfrom[strictly_before]": (to_date + timedelta(days=1)).strftime(
                    "%Y-%m-%d"
                ),
                "validfrom[after]": from_date.strftime("%Y-%m-%d"),
            }

            response = requests.get(
                url=NED_API_URL,
                headers=HEADERS_NED,
                params=params,
                allow_redirects=False,
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"Failed to download production data: {response.status_code} {response.text}"
                )

            response_dict = response.json()
            data = response_dict.get("hydra:member", [])
            responses.extend(data)

            # Check for next page
            view = response_dict.get("hydra:view", {})
            if "hydra:next" in view:
                page += 1
            else:
                break

        for row in responses:
            valid_from, valid_to = (
                row["validfrom"].replace("T", " ").split("+")[0],
                row["validto"].replace("T", " ").split("+")[0],
            )
            yr = valid_from[:4]
            out_file = (
                DATA_DIR
                / "NED_DATASET"
                / f"{TYPE_PATH.get(type, type.upper())}/{TYPE_FILE.get(type,type).lower()}-{yr}-uur-data.csv"
            )

            out_file.parent.mkdir(parents=True, exist_ok=True)

            add_headers = not out_file.exists()
            if not out_file.exists() or not any(
                line.startswith(f'"{valid_from}"')
                for line in open(out_file, "r", encoding="utf-8")
            ):
                with open(out_file, "a", newline="", encoding="utf-8") as f:
                    if add_headers:
                        f.write(
                            '"validfrom (UTC)","validto (UTC)",point,type,granularity,timezone,activity,classification,'
                            '"capacity (kW)","volume (kWh)",percentage,"emission (kg CO2)","emissionfactor (kg CO2/kWh)"\n'
                        )
                    f.write(
                        f'"{valid_from}","{valid_to}",Nederland,{type},Hour,UTC,Providing,Current,'
                        f"{row['capacity']},{row['volume']},{row['percentage']},{row['emission']},{row['emissionfactor']}\n"
                    )


def download_price_data(from_date: date, to_date: date):
    from_date_str = from_date.strftime("%Y%m%d%H%M")
    # Add 1 day as it is exclusive
    to_date_str = (to_date + timedelta(days=1)).strftime("%Y%m%d%H%M")

    params = {
        "documentType": "A44",
        "in_Domain": BIDDING_ZONE["NL"],
        "out_Domain": BIDDING_ZONE["NL"],
        "periodStart": from_date_str,
        "periodEnd": to_date_str,
        "securityToken": ENTSOE_API_KEY,
    }
    # Get data from api
    r = requests.get(ENTSOE_API_URL, params=params, headers=HEADERS_ENTSOE)

    if r.status_code != 200:
        raise RuntimeError(f"Failed to download price data: {r.status_code} {r.text}")

    soup = BeautifulSoup(r.text, "xml")
    time_series = soup.find_all("TimeSeries")
    price_data = []
    for series in time_series:
        period = series.find("Period")
        start = period.find("timeInterval").find("start").text
        resolution = period.find("resolution").text
        points = period.find_all("Point")
        series_data = []
        for point in points:
            position = int(point.find("position").text)
            price_amount = float(point.find("price.amount").text)
            # Calculate timestamp based on position and resolution
            if resolution == "PT60M":
                timestamp = datetime.fromisoformat(start[:10]) + timedelta(
                    hours=position - 1
                )
            elif resolution == "PT15M":
                timestamp = datetime.fromisoformat(start[:10]) + timedelta(
                    minutes=15 * (position - 1)
                )
            else:
                raise NotImplementedError(f"Resolution {resolution} not implemented")
            series_data.append((timestamp, price_amount))

        if resolution == "PT15M":
            # Aggregate 15-min data to hourly by averaging
            hourly_data = {}
            for timestamp, price in series_data:
                hour_timestamp = timestamp.replace(minute=0)
                if hour_timestamp not in hourly_data:
                    hourly_data[hour_timestamp] = []
                hourly_data[hour_timestamp].append(price)
            for hour_timestamp, prices in hourly_data.items():
                avg_price = sum(prices) / len(prices)
                price_data.append((hour_timestamp, avg_price))
        else:
            price_data.extend(series_data)

    # Write to file
    price_data_dir = DATA_DIR / "ENTSOE_DATA/DAY_AHEAD_PRICE"
    price_data_dir.mkdir(parents=True, exist_ok=True)

    for timestamp, price in price_data:
        yr = timestamp.year

        out_file = price_data_dir / f"ENTSOE_ENERGY_PRICES_{yr}.csv"
        add_headers = not out_file.exists()

        formatted_timestamp = " - ".join(
            [
                timestamp.strftime("%d/%m/%Y %H:%M:00"),
                (timestamp + timedelta(hours=1)).strftime("%d/%m/%Y %H:%M:00"),
            ]
        )
        if not out_file.exists() or not any(
            line.startswith(f'"{formatted_timestamp}"')
            for line in open(out_file, "r", encoding="utf-8")
        ):
            with open(out_file, "a", newline="", encoding="utf-8") as f:
                if add_headers:
                    f.write(
                        '"MTU (CET/CEST)","Area","Sequence","Day-ahead Price (EUR/MWh)","Intraday Period (CET/CEST)","Intraday Price (EUR/MWh)"\n'
                    )

                f.write(
                    f'"{formatted_timestamp}","BZN|NL","Without Sequence","{price}","",""\n'
                )
