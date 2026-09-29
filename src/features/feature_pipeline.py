import pandas as pd
import logging
from features.calendar import add_calendar
from features.lags import add_lags
from features.city import add_city_and_aviation_features
from features.weather import add_weather_features
from utils.geo import get_coordinates
from utils.weather_api import fetch_weather_for_dates
from features.station_names import join_station_names
from datetime import date, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

def create_master_dataset(main_df: pd.DataFrame, stations_df: pd.DataFrame, coords_path: str, weather_cache_path: str, coords_df: pd.DataFrame | None = None) -> pd.DataFrame:
    log.info(f"Старт пайплайна. Строк: {len(main_df)}, маршрутов: {main_df['PZD'].nunique()}")

    main_df = main_df.copy()
    main_df['DATAOTP'] = pd.to_datetime(main_df['DATAOTP'])
    main_df.sort_values(['PZD', 'STANOTP', 'STANNAZN', 'DATAOTP'], inplace=True)

    # 1. Джойн с названиями станций
    log.info("Шаг 1/5 | Джойн с названиями станций...")
    df = join_station_names(main_df, stations_df)
    log.info(f"         Готово. Строк: {len(df)}")

    # 2. Координаты — только для нужных станций
    log.info("Шаг 2/5 | Координаты...")
    needed_stations = pd.concat([
        df['STANOTP_NAME'], df['STANNAZN_NAME']
    ]).dropna().unique()

    if coords_df is None:
        coords_df = get_coordinates(df, cache_path=coords_path)

    # Фильтруем координаты только по нужным станциям
    coords_df = coords_df[coords_df['station_name'].isin(needed_stations)]
    log.info(f"         Готово. Нужных станций: {len(coords_df)}")

    # 3. Погода — только нужные станции, только последние 30 дней
    log.info("Шаг 3/5 | Погода...")
    end_date = df['DATAOTP'].max()
    start_date = df['DATAOTP'].min() - timedelta(days=30) 
    unique_date_coords = (
        pd.concat([
            df[['DATAOTP', 'STANOTP_NAME']].rename(columns={'STANOTP_NAME': 'station_name'}),
            df[['DATAOTP', 'STANNAZN_NAME']].rename(columns={'STANNAZN_NAME': 'station_name'}),
        ])
        .drop_duplicates()
        .merge(coords_df[['station_name', 'lat', 'lon']], on='station_name', how='left')
        .dropna(subset=['lat', 'lon'])
    )

    log.info(f"         Пар (дата, станция): {len(unique_date_coords)} | Период: {start_date.date()} → {end_date.date()}")

    weather_df = fetch_weather_for_dates(
        unique_date_coords,
        cache_path=weather_cache_path,
        start=start_date.strftime('%Y-%m-%d'),
        end=end_date.strftime('%Y-%m-%d')
    )

    weather_df = weather_df[
        weather_df['station_name'].isin(needed_stations)
    ]
    log.info(f"         Погода после фильтрации: {len(weather_df)} строк")

    # 4. Признаки
    log.info("Шаг 4/5 | Признаки...")

    log.info("  4.1 | Погодные...")
    weather_df = add_weather_features(weather_df)
    df = df.merge(weather_df, left_on=['DATAOTP', 'STANOTP_NAME'], right_on=['DATAOTP', 'station_name'], how='inner')
    log.info(f"       Строк: {len(df)}, колонок: {len(df.columns)}")

    log.info("  4.2 | Календарные...")
    df = add_calendar(df)
    log.info(f"       Строк: {len(df)}, колонок: {len(df.columns)}")

    log.info("  4.3 | Городские и авиационные...")
    df = add_city_and_aviation_features(df)
    log.info(f"       Строк: {len(df)}, колонок: {len(df.columns)}")

    log.info("  4.4 | Лаговые...")
    df = add_lags(df)
    log.info(f"       Строк: {len(df)}, колонок: {len(df.columns)}")

    before = len(df)
    log.info(f"         Удалено NaN строк: {before - len(df)}")

    log.info(f"Шаг 5/5 | Готово. Итоговых строк: {len(df)}")
    return df