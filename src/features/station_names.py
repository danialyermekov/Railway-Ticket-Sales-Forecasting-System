import pandas as pd

def join_station_names(df: pd.DataFrame, stations_df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет названия станций по коду."""
    stations_dict = dict(zip(
        stations_df['Код станции'].astype(str),
        stations_df['Полное название станции'].astype(str)
    ))

    df = df.copy()
    df['STANOTP'] = df['STANOTP'].astype(str)
    df['STANNAZN'] = df['STANNAZN'].astype(str)
    df['STANOTP_NAME'] = df['STANOTP'].map(stations_dict)
    df['STANNAZN_NAME'] = df['STANNAZN'].map(stations_dict)

    missing = df[['STANOTP_NAME', 'STANNAZN_NAME']].isna().sum()
    if missing.any():
        print(f"Не найдены названия:\n{missing[missing > 0]}")

    return df