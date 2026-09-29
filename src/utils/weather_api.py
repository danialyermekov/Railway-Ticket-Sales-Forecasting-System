import os
import time
import requests
import pandas as pd
from tqdm import tqdm

CACHE_PATH = '../artifacts/weather_cache.csv'
API_URL = 'https://archive-api.open-meteo.com/v1/archive'
DAILY_VARS = [
    'temperature_2m_mean', 'temperature_2m_max', 'temperature_2m_min',
    'precipitation_sum', 'snowfall_sum', 'windspeed_10m_max',
    'winddirection_10m_dominant', 'precipitation_hours',
    'weathercode', 'shortwave_radiation_sum'
]


# ─── Вспомогательная ──────────────────────────────────────────────────────────

def _to_date_str(d) -> str:
    """Приводит дату любого типа к строке 'YYYY-MM-DD'."""
    return pd.Timestamp(d).strftime('%Y-%m-%d')


# ─── Приватные функции ────────────────────────────────────────────────────────

def _build_params(lat: float, lon: float, start: str, end: str) -> dict:
    return {
        'latitude': lat,
        'longitude': lon,
        'start_date': start,  # всегда строка — см. _to_date_str
        'end_date': end,
        'timezone': 'Asia/Almaty',
        'daily': ','.join(DAILY_VARS)
    }


def _request_station(
    station: str, lat: float, lon: float, start: str, end: str
) -> pd.DataFrame | None:
    """Запрашивает погоду для одной станции. Возвращает DataFrame или None."""
    params = _build_params(lat, lon, start, end)

    while True:
        try:
            r = requests.get(API_URL, params=params, timeout=15)

            if r.status_code == 200:
                data = r.json().get('daily', {})
                if not data:
                    print(f"\n[{station}] Пустой ответ от API.")
                    return None
                df = pd.DataFrame(data)
                df['station_name'] = station
                df.rename(columns={'time': 'DATAOTP'}, inplace=True)
                return df

            elif r.status_code == 429:
                print(f"\n[{station}] Лимит запросов. Жду 66 сек...")
                time.sleep(66)
                r2 = requests.get(API_URL, params=params, timeout=15)
                if r2.status_code == 429:
                    print("Дневной лимит исчерпан. Останавливаем загрузку.")
                    return None

            elif r.status_code == 400:
                # FIX: обрабатываем 400 — обычно неверные даты или координаты
                try:
                    reason = r.json().get('reason', r.text)
                except Exception:
                    reason = r.text
                print(f"\n[{station}] Ошибка 400: {reason}. Пропускаю.")
                return None

            else:
                print(f"\n[{station}] Ошибка {r.status_code}. Пропускаю.")
                return None

        except Exception as e:
            print(f"\n[{station}] Ошибка сети: {e}. Жду 10 сек...")
            time.sleep(10)


def _load_cache(cache_path: str) -> pd.DataFrame:
    if os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, parse_dates=['DATAOTP'])
            # Дропаем артефактные индекс-колонки ('Unnamed: 0', 'Unnamed: 0.1' и т.п.)
            unnamed = [c for c in df.columns if c.startswith('Unnamed')]
            if unnamed:
                df = df.drop(columns=unnamed)
            return df.drop_duplicates(subset=['station_name', 'DATAOTP'])
        except Exception as e:
            print(f"Ошибка загрузки кэша погоды: {e}")
    return pd.DataFrame()


def _append_to_cache(df: pd.DataFrame, cache_path: str) -> None:
    """Дописывает строки в CSV без перезаписи всего файла."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    file_exists = os.path.isfile(cache_path)
    df.to_csv(cache_path, mode='a', index=False, header=not file_exists, encoding='utf-8')


# ─── Публичные функции ────────────────────────────────────────────────────────

def fetch_weather(
    stations_df: pd.DataFrame,
    start: str = '2023-01-01',
    end: str = '2026-03-31',
    cache_path: str = CACHE_PATH,
) -> pd.DataFrame:
    """
    Одноразовая загрузка исторической погоды для всех станций.
    Пропускает уже загруженные станции из кэша.
    """
    start = _to_date_str(start)
    end = _to_date_str(end)

    cache = _load_cache(cache_path)

    cached_stations = set()
    if not cache.empty and 'station_name' in cache.columns:
        cached_stations = set(cache['station_name'].dropna().unique())

    to_fetch = (
        stations_df[
            (~stations_df['station_name'].isin(cached_stations)) &
            (stations_df['lat'].notna())
        ]
        .drop_duplicates(subset=['station_name'])
    )

    print(f"Уже в кэше: {len(cached_stations)} станций.")
    print(f"Нужно догрузить: {len(to_fetch)} станций.")

    if to_fetch.empty:
        return cache

    for row in tqdm(to_fetch.itertuples(index=False), total=len(to_fetch), desc="Загрузка погоды"):
        result = _request_station(row.station_name, row.lat, row.lon, start, end)
        if result is None:
            break
        _append_to_cache(result, cache_path)

    return _load_cache(cache_path)


def fetch_weather_for_dates(
    stations_df: pd.DataFrame,
    start,
    end,
    cache_path: str = CACHE_PATH,
) -> pd.DataFrame:
    """
    Для пайплайна — берёт погоду из кэша,
    догружает только станции, у которых не покрыт запрошенный диапазон дат.

    stations_df должен содержать колонки: station_name, lat, lon.
    """
    # FIX: нормализуем даты — принимаем str, datetime, Timestamp
    start_str = _to_date_str(start)
    end_str = _to_date_str(end)
    expected_dates = set(
        pd.date_range(start_str, end_str, freq='D').strftime('%Y-%m-%d')
    )

    cache = _load_cache(cache_path)

    stations = (
        stations_df[stations_df['lat'].notna()]
        .drop_duplicates(subset=['station_name'])
    )

    to_fetch_rows = []

    for row in stations.itertuples(index=False):
        station = row.station_name

        if cache.empty or 'station_name' not in cache.columns:
            to_fetch_rows.append(row)
            continue

        station_cache = cache[cache['station_name'] == station]

        if station_cache.empty:
            to_fetch_rows.append(row)
            continue

        # FIX: проверяем именно покрытие дат, а не просто наличие станции
        cached_dates = set(station_cache['DATAOTP'].dt.strftime('%Y-%m-%d'))
        missing_dates = expected_dates - cached_dates

        if missing_dates:
            to_fetch_rows.append(row)

    if not to_fetch_rows:
        print("Погода актуальна, загрузка не нужна.")
        return cache

    print(f"Догружаем погоду для {len(to_fetch_rows)} станций (диапазон {start_str} — {end_str})...")

    for row in tqdm(to_fetch_rows, total=len(to_fetch_rows), desc="Догрузка погоды"):
        result = _request_station(row.station_name, row.lat, row.lon, start_str, end_str)
        if result is None:
            # Не прерываем весь цикл — переходим к следующей станции
            continue
        _append_to_cache(result, cache_path)

    return _load_cache(cache_path)
