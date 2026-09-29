import pandas as pd


data_path = '../data/processed_datasets/'
def data_load(horizon: str) -> tuple:
    '''Функция для загрузки датасетов для обучения и валидации'''
    X_train = pd.read_parquet(f'{data_path}X_train_{horizon}.parquet')
    y_train = pd.read_parquet(f'{data_path}y_train_{horizon}.parquet')
    X_val = pd.read_parquet(f'{data_path}X_val_{horizon}.parquet')
    y_val = pd.read_parquet(f'{data_path}y_val_{horizon}.parquet')
    X_test = pd.read_parquet(f'{data_path}X_test_{horizon}.parquet')
    y_test = pd.read_parquet(f'{data_path}y_test_{horizon}.parquet')

    return X_train, y_train, X_val, y_val, X_test, y_test