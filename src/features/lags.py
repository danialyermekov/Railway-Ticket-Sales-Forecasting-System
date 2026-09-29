import pandas as pd

def add_lags(main_df: pd.DataFrame, 
    date_col: str ='DATAOTP', 
    train_col: str ='PZD', 
    buy_col: str ='KOLPM',
    station_from_col: str ='STANOTP',
    station_to_col: str ='STANNAZN'
) -> pd.DataFrame:
    """
    Добавляет лаговые фичи
    """

    df = main_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    group_keys = [train_col, station_from_col, station_to_col]
    
    df = df.sort_values(group_keys + [date_col]).reset_index(drop=True)
    
    group = df.groupby(group_keys)[buy_col]

    for lag in [1, 7, 14, 30]:
        df[f'{buy_col}_lag_{lag}'] = group.shift(lag)
        df[f'{buy_col}_diff_{lag}'] = group.transform(lambda x: x.shift(1).diff(lag))

    shifted_group = df.groupby(group_keys)[f'{buy_col}_lag_1']

    for window in [7, 14, 30]:
        df[f'{buy_col}_roll_mean_{window}'] = shifted_group.transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f'{buy_col}_roll_std_{window}']  = shifted_group.transform(lambda x: x.rolling(window, min_periods=2).std())
    
    df['train_hist_mean'] = shifted_group.transform(lambda x: x.expanding(min_periods=1).mean())
    df['train_hist_max']  = shifted_group.transform(lambda x: x.expanding(min_periods=1).max())
    
    return df