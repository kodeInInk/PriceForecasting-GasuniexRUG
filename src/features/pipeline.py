from src.data.operations import (
    DropColumns,
    CombineColumns,
    IndexShift,
    CompareColumns,
    TransformColumn,
    AddTimeColumns,
    Sequence,
    Operation,
)

from src.utils.datasets import get_hourly_columns
from datetime import timedelta

RENEWABLE_WEATHER_COLS = [
    "mean_wind_direction",
    "mean_wind_speed",
    "maximum_wind_gust",
    "global_solar_radiation",
    "cloud_cover",
]
RENEWABLE_PRODUCTION_COLS = ["SOLAR_volume", "WIND_TOTAL_VOLUME"]
NON_RENEWABLE_PRODUCTION_COLS = [
    "BIOMASS_volume",
    "GAS_volume",
    "COAL_volume",
    "COGENERATION_volume",
]

WEATHER_LOW_DAILY_VAR = (
    [  # there are more cols with low var the ones already dropped are not included here
        "vapor_pressure",
        "air_pressure",
        "temperature_combined",
        "ice_formation",
    ]
)
PROD_LOW_DAILY_VAR = [
    "TRASH_volume",
    "NUCLEAR_volume",
]  # there are more cols with low var the ones already dropped are not included here
WEATHER_DROP_COLS = [
    "present_weather_code",
    "fog",
    "thunder",
    "indicator_present_weather_code",
    "rainfall",
    "air_temperature_10_cm_minimum",
    "precipitation_duration",
    "snow",
    "precipitation_amount",
    "sunshine_duration",
]
PROD_DROP_COLS = ["OTHER_volume"]


def _combine_cols_by_hour(
    cols: list[str], new_col: str, daily: bool, method="mean"
) -> Operation:
    if daily:
        combines = [
            CombineColumns(
                new_column=new_col + f"_{h:02d}",
                columns_to_combine=[c + f"_{h:02d}" for c in cols],
                method=method,
            )
            for h in range(24)
        ]
        return Sequence(combines)
    else:
        return CombineColumns(
            new_column=new_col, columns_to_combine=cols, method=method
        )


def get_weather_pipeline(daily: bool = False) -> Sequence:
    ops = []
    drop_cols = (
        sum([get_hourly_columns(col) for col in WEATHER_DROP_COLS], [])
        if daily
        else WEATHER_DROP_COLS
    )
    drop = DropColumns(columns=drop_cols)
    ops.append(drop)

    temp_combine = _combine_cols_by_hour(
        cols=["temperature", "dew_point_temperature"],
        new_col="temperature_combined",
        daily=daily,
    )
    ops.append(temp_combine)

    if daily:  # we need to combine the cols with low daily variance
        low_var_cols = [(col, get_hourly_columns(col)) for col in WEATHER_LOW_DAILY_VAR]

        combining = Sequence(
            [CombineColumns(base, cols, method="mean") for base, cols in low_var_cols]
        )
        ops.append(combining)

    return Sequence(ops)


def get_production_pipeline(daily: bool = False) -> Sequence:
    ops = []

    wind_combine = _combine_cols_by_hour(
        cols=["WIND_SEA_volume", "WIND_LAND_volume"],
        new_col="WIND_TOTAL_VOLUME",
        daily=daily,
    )
    ops.append(wind_combine)

    drop_cols = (
        sum([get_hourly_columns(col) for col in PROD_DROP_COLS], [])
        if daily
        else PROD_DROP_COLS
    )
    drop = DropColumns(columns=drop_cols)
    ops.append(drop)

    if daily:  # we need to combine the cols with low daily variance
        low_var_cols = [(col, get_hourly_columns(col)) for col in PROD_LOW_DAILY_VAR]

        combining = Sequence(
            [CombineColumns(base, cols, method="mean") for base, cols in low_var_cols]
        )
        ops.append(combining)

    return Sequence(ops)


def get_forecast_production_pipeline(daily: bool = False) -> Sequence:
    ops = []

    wind_combine = _combine_cols_by_hour(
        cols=["ONSHORE", "OFFSHORE"],
        new_col="WIND",
        daily=daily,
    )
    ops.append(wind_combine)

    return Sequence(ops)


def get_price_pipeline(daily: bool = False) -> Sequence:
    # TODO: Consider adding log transform here?
    idx = (
        IndexShift(timedelta(hours=-1)) if not daily else IndexShift(timedelta(days=-1))
    )
    return Sequence([idx])


def get_low_feature_pipeline(daily: bool = False) -> Sequence:
    # Drop renewables from weather as covered by production
    drop_cols = (
        sum([get_hourly_columns(col) for col in RENEWABLE_WEATHER_COLS], [])
        if daily
        else RENEWABLE_WEATHER_COLS
    )
    drop = DropColumns(columns=drop_cols)

    # Combine renewables in production
    combine_renew = _combine_cols_by_hour(
        RENEWABLE_PRODUCTION_COLS, "RENEWABLE_volume", daily, "L2"
    )
    combine_non_renew = _combine_cols_by_hour(
        NON_RENEWABLE_PRODUCTION_COLS, "NON_RENEWABLE_volume", daily, "L2"
    )

    return Sequence([drop, combine_renew, combine_non_renew])
