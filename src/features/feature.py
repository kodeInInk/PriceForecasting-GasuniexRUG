import time
from zoneinfo import ZoneInfo

TZ_AMS = ZoneInfo("Europe/Amsterdam")
from src.data.datasets import (
    CombinedDataset,
    WeatherDataset,
    WeatherDatasetDay,
    ProductionDataset,
    ProductionDatasetDay,
    PriceDataset,
    PriceDatasetDay,
    ForecastProductionDataset,
    ForecastProductionDatasetDay,
)
from src.features.pipeline import (
    get_price_pipeline,
    get_production_pipeline,
    get_weather_pipeline,
    get_low_feature_pipeline,
    get_forecast_production_pipeline,
)
from src.data.operations import AddTimeColumns
from datetime import datetime, timedelta


def get_standard_dataset(
    start_date: datetime, end_date: datetime, daily: bool = True
) -> CombinedDataset:
    timeshift = timedelta(hours=1) if not daily else timedelta(days=1)
    if daily:
        weather = WeatherDatasetDay(start_date, end_date)
        prod = ProductionDatasetDay(start_date, end_date)
        timeshift = timedelta(days=1)
        price_end = (end_date + timeshift) - timedelta(hours=1)
        price = PriceDatasetDay(
            datetime_as_utc(start_date + timeshift), datetime_as_utc(price_end)
        )
    else:
        weather = WeatherDataset(start_date, end_date)
        prod = ProductionDataset(start_date, end_date)
        price = PriceDataset(start_date + timeshift, end_date + timeshift)

    weather_pipeline = get_weather_pipeline(daily)
    prod_pipeline = get_production_pipeline(daily)
    price_pipeline = get_price_pipeline(daily)

    weather.apply_operation(weather_pipeline)
    prod.apply_operation(prod_pipeline)
    price.apply_operation(price_pipeline)
    combined = CombinedDataset(weather, prod, target=price)
    combined.apply_operation(AddTimeColumns())

    return combined


def datetime_as_utc(dt: datetime) -> datetime:
    # interprets naive datetimes as Amsterdam local, then convert to UTC
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ_AMS)
    return dt.astimezone(tz=ZoneInfo("UTC"))


def get_production_dataset(
    start_date: datetime, end_date: datetime, daily: bool = True
) -> CombinedDataset:
    timeshift = timedelta(hours=1) if not daily else timedelta(days=1)

    if daily:
        prod = ProductionDatasetDay(start_date, end_date)
        price_end = end_date + timeshift
        price = PriceDatasetDay(start_date + timeshift, price_end)
    else:
        prod = ProductionDataset(start_date, end_date)
        price = PriceDataset(start_date + timeshift, end_date + timeshift)

    prod_pipeline = get_production_pipeline(daily)
    price_pipeline = get_price_pipeline(daily)

    prod.apply_operation(prod_pipeline)
    price.apply_operation(price_pipeline)
    combined = CombinedDataset(prod, target=price)
    combined.apply_operation(AddTimeColumns())

    return combined


def get_production_only_dataset(
    start_date: datetime, end_date: datetime, daily: bool = True
) -> ProductionDatasetDay:
    if daily:
        prod = ProductionDatasetDay(start_date, end_date)
    else:
        prod = ProductionDataset(start_date, end_date)

    prod_pipeline = get_production_pipeline(daily)
    price_pipeline = get_price_pipeline(daily)

    prod.apply_operation(prod_pipeline)
    prod.apply_operation(AddTimeColumns())
    return prod


def get_low_feature_dataset(
    start_date: datetime, end_date: datetime, daily: bool = True
) -> CombinedDataset:
    standard = get_standard_dataset(start_date, end_date, daily)
    decrease_features = get_low_feature_pipeline(daily)

    standard.apply_operation(decrease_features)
    return standard


def get_forecast_production_dataset(
    start_date: datetime, end_date: datetime, daily: bool = True
) -> CombinedDataset:
    timeshift = timedelta(hours=1) if not daily else timedelta(days=1)

    if daily:
        prod = ForecastProductionDatasetDay(start_date, end_date)
        timeshift = timedelta(days=1)
        price_end = (end_date + timeshift) - timedelta(hours=1)
        price = PriceDatasetDay(
            datetime_as_utc(start_date + timeshift), datetime_as_utc(price_end)
        )
    else:
        prod = ForecastProductionDataset(start_date, end_date)
        price = PriceDataset(start_date + timeshift, end_date + timeshift)

    prod_pipeline = get_forecast_production_pipeline(daily)
    price_pipeline = get_price_pipeline(daily)

    prod.apply_operation(prod_pipeline)
    price.apply_operation(price_pipeline)

    combined = CombinedDataset(prod, target=price)
    combined.apply_operation(AddTimeColumns())

    return combined
