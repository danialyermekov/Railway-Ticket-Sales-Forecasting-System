from sklearn.metrics import mean_absolute_error
from metrics.wape import wape
import pandas as pd

def baseline_comparison(df: pd.DataFrame, method_col: str = 'KOLPM', target_col: str = 'KOLPM') -> pd.DataFrame:
    '''Функция для создания таблицы с метриками наивных прогнозов'''
    
    methods = ['lag_1', 'lag_7', 'lag_14', 'lag_30', 'roll_mean_7', 'roll_mean_14', 'roll_mean_30']
    
    results = []
    
    for method in methods:
        col_name = f"{method_col}_{method}"

        if col_name in df.columns:
            
            valid_idx = df[col_name].notna()
            y_true = df.loc[valid_idx, target_col]
            y_pred = df.loc[valid_idx, col_name]
            
            results.append({
                'baseline': method,
                'mae': mean_absolute_error(y_true, y_pred),
                'wape': wape(y_true, y_pred)
            })
    
    return pd.DataFrame(results)