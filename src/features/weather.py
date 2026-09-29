import pandas as pd

def add_weather_features(df: pd.DataFrame, date_col: str ='DATAOTP', station_col: str ='station_name') -> pd.DataFrame:
    '''
    Добовление погодных признаков к основному датасету
    '''
    df = df.copy()
    df = df.sort_values([station_col, date_col]).reset_index(drop=True)
    df[date_col] = pd.to_datetime(df[date_col])

    # 2. Базовые разницы (текущий день)
    df['temp_range'] = df['temperature_2m_max'] - df['temperature_2m_min']

    df['temp_change'] = df.groupby('station_name')['temperature_2m_mean'].diff().fillna(0)

    # 3. Экстремумы (текущий день)
    df['is_extreme_cold']  = (df['temperature_2m_min'] < -20).astype(int)
    df['is_extreme_heat']  = (df['temperature_2m_max'] > 35).astype(int)
    df['is_heavy_wind']    = (df['windspeed_10m_max'] > 15).astype(int)
    
    # Переход через 0 (Гололедица)
    df['is_freezing_cycle'] = ((df['temperature_2m_min'] < 0) & (df['temperature_2m_max'] > 0)).astype(int)

    # 4. Осадки и видимость (по кодам погоды)
    df['is_fog']           = df['weathercode'].between(45, 48).astype(int)
    df['is_rain']          = df['weathercode'].between(51, 67).astype(int)
    df['is_snow_weather']  = df['weathercode'].between(71, 77).astype(int)
    df['is_storm']         = ((df['is_snow_weather']) & (df['is_heavy_wind'])).astype(int)
    
    # 5. Использование квантиля (БЕЗ утечки)
    # Считаем порог 90-го квантиля за последние 60 дней для каждой станции
    df['snow_quantile_90'] = df.groupby('station_name')['snowfall_sum']\
                               .transform(lambda x: x.shift(1).rolling(60, min_periods=10).quantile(0.9))
    df['is_heavy_snow'] = (df['snowfall_sum'] > df['snow_quantile_90']).astype(int)
    
    # 6. Накопленный снег (БЕЗ утечки, через shift)
    df['snow_accum_3d'] = df.groupby('station_name')['snowfall_sum'].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).sum()
    )
    df['snow_accum_7d'] = df.groupby('station_name')['snowfall_sum'].transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).sum()
    )

    # 7. Лаги и скользящие средние (через groupby)
    for col in ['temperature_2m_mean', 'windspeed_10m_max', 'snowfall_sum']:
        df[f'{col}_lag1'] = df.groupby('station_name')[col].shift(1)
        df[f'{col}_roll7'] = df.groupby('station_name')[col].transform(
            lambda x: x.shift(1).rolling(7, min_periods=1).mean()
        )

    # 8. Аномалии 
    df['rolling_month_avg'] = df.groupby('station_name')['temperature_2m_mean']\
                                .transform(lambda x: x.shift(1).rolling(window=30, min_periods=7).mean())

    # Аномалия - это насколько сегодня холоднее/теплее, чем обычно в это время
    df['temp_anomaly'] = df['temperature_2m_mean'] - df['rolling_month_avg']
    
    # Удаляем промежуточную колонку с квантилем
    df.drop(columns=['snow_quantile_90'], inplace=True)
    df.dropna(inplace=True)
    return df