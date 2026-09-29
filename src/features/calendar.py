import holidays
import pandas as pd
import numpy as np


def add_calendar(
    main_df: pd.DataFrame, 
    date_col: str ='DATAOTP', 
    train_col: str ='PZD', 
    station_from_col: str ='STANOTP',
    station_to_col: str ='STANNAZN'
) -> pd.DataFrame:
    """Добавление календарных фич"""
    
    df = main_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    group_keys = [train_col, station_from_col, station_to_col]
    df = df.sort_values(group_keys + [date_col]).reset_index(drop=True)
    dt = df[date_col]

    years = sorted(dt.dt.year.unique().tolist())
    kz_holidays = holidays.Kazakhstan(years=years)
    holiday_dates = pd.to_datetime(list(kz_holidays.keys()))

    df['holiday_name'] = dt.map(kz_holidays).fillna('')
    df['is_holiday'] = df['holiday_name'].ne('').astype(int)
    df['is_new_year_period'] = (((dt.dt.month == 12) & (dt.dt.day >= 29)) | ((dt.dt.month == 1) & (dt.dt.day <= 4))).astype(int)
    df['is_nauryz_period'] = ((dt.dt.month == 3) & (dt.dt.day.between(20, 24))).astype(int)
    df['is_ramadan_or_qurban'] = df['holiday_name'].str.contains('Qurban|Kurban|Ramadan|Oraza', case=False, na=False).astype(int)

    df['day_of_week'] = dt.dt.dayofweek
    df['day_of_month'] = dt.dt.day
    df['month'] = dt.dt.month
    df['day_of_year'] = dt.dt.dayofyear
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    df['season_num'] = df['month'].map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3})
    df['is_summer'] = dt.dt.month.isin([6, 7, 8]).astype(int)
    df['summer_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['summer_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    df['summer_x_weekend'] = df['is_summer'] * df['is_weekend']
    df.drop(columns=['holiday_name'], inplace=True)

    vacation_ranges = [
        ('2024-12-29', '2025-01-08'), ('2025-03-21', '2025-03-31'), ('2025-05-25', '2025-08-31'),
        ('2025-10-27', '2025-11-02'), ('2025-12-29', '2026-01-07'), ('2026-03-19', '2026-03-29'),
        ('2026-05-25', '2026-08-31')
    ]
    mask = pd.Series(False, index=df.index)
    for start, end in vacation_ranges:
        mask |= dt.between(pd.Timestamp(start), pd.Timestamp(end))
    df['is_school_vacation'] = mask.astype(int)


    holiday_arr = holiday_dates.values.astype('datetime64[D]')
    dt_arr = dt.values.astype('datetime64[D]')
    diffs = np.abs((dt_arr[:, None] - holiday_arr[None, :]).astype(int))
    df['days_to_holiday'] = diffs.min(axis=1)
    df['is_pre_holiday_3d'] = (df['days_to_holiday'] <= 3).astype(int)

    return df