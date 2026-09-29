from dateutil.relativedelta import relativedelta
import pandas as pd

def split_time_series(df: pd.DataFrame, date_col: str = None ,group_cols: list=['PZD', 'STANOTP', 'STANNAZN']) -> tuple:
    """
    Разделяет данные на Train, Val, Test с учетом хронологии.
    Внутри каждого набора данные сортируются по поезду, станциям и дате.
    """
    if date_col is not None and date_col in df.columns:
        df.set_index(date_col,inplace=True)

    df = df.sort_index()

    max_date = df.index.max()
    test_start = max_date - relativedelta(months=3)
    val_start = test_start - relativedelta(months=3)
    
    train = df[df.index < val_start].copy()
    val = df[(df.index >= val_start) & (df.index < test_start)].copy()
    test = df[df.index >= test_start].copy()

    sort_order = group_cols + [df.index.name]
    
    train = train.sort_values(by=sort_order)
    val = val.sort_values(by=sort_order)
    test = test.sort_values(by=sort_order)
    
    print(f"Разделение завершено (с групповой сортировкой):")
    print(f"Train: до {val_start.date()} | {len(train)} строк")
    print(f"Val:   {val_start.date()} - {test_start.date()} | {len(val)} строк")
    print(f"Test:  от {test_start.date()} | {len(test)} строк")
    
    return train, val, test