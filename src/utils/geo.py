from geopy.geocoders import Nominatim
from tqdm import tqdm
import pandas as pd
import time
import os

import json

CACHE_PATH = "data/external/coords_cache.csv"

geolocator = Nominatim(user_agent="kz_railway_project")


def _geocode_station(location_name: str) -> tuple[float, float] | tuple[None, None]:
    """Геокодирование одной станции с тремя fallback-запросами."""
    if pd.isna(location_name) or location_name == "":
        return None, None

    queries = [
        f"{location_name}, Казахстан",
        f"станция {location_name}, Казахстан",
        f"село {location_name}, Казахстан",
    ]
    for query in queries:
        try:
            location = geolocator.geocode(query, timeout=10)
            if location:
                return location.latitude, location.longitude
            time.sleep(1)
        except Exception:
            continue

    return None, None


def _load_cache(cache_path: str) -> pd.DataFrame:
    if os.path.exists(cache_path):
        try:
            return pd.read_csv(cache_path)
        except Exception as e:
            print(f"Ошибка загрузки кэша: {e}")
    return pd.DataFrame(columns=["station_name", "lat", "lon"])


def _save_cache(cache_df: pd.DataFrame, cache_path: str) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    cache_df.to_csv(cache_path, index=False)


def get_coordinates(df: pd.DataFrame, cache_path: str = CACHE_PATH) -> pd.DataFrame:
    """
    Возвращает DataFrame со столбцами [station_name, lat, lon].
    Уже найденные координаты берёт из кэша, новые сохраняет.
    """
    unique_stations = pd.unique(df[["STANOTP_NAME", "STANNAZN_NAME"]].values.ravel("K"))
    unique_stations = [s for s in unique_stations if pd.notna(s) and s != ""]

    cache_df = _load_cache(cache_path)
    cached_stations = cache_df["station_name"].tolist()

    to_fetch = [s for s in unique_stations if s not in cached_stations]

    if to_fetch:
        print(f"Геокодирование {len(to_fetch)} новых станций...")
        new_records = []
        for station in tqdm(to_fetch):
            lat, lon = _geocode_station(station)
            new_records.append({"station_name": station, "lat": lat, "lon": lon})
            time.sleep(1.2)

        # Обновляем кэш и сохраняем
        if new_records:
            new_df = pd.DataFrame(new_records)
            cache_df = pd.concat([cache_df, new_df], ignore_index=True)
            _save_cache(cache_df, cache_path)
    else:
        print("Все координаты найдены в кэше.")

    return cache_df[cache_df["station_name"].isin(unique_stations)].copy()
