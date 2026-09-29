import optuna
from lightgbm import LGBMRegressor, early_stopping
from sklearn.metrics import mean_absolute_error
import numpy as np
from metrics.wape import wape
import logging
optuna.logging.set_verbosity(optuna.logging.INFO)

def lgbm_tuning(X_train, y_train, X_val, y_val, target_log: bool = False):
    if target_log:
        y_train_fit = np.log1p(y_train)
        y_val_fit = np.log1p(y_val)
    else:
        y_train_fit = y_train
        y_val_fit = y_val
        
    def objective_lgbm(trial):
        params_lgbm = {
            'num_leaves':        trial.suggest_int('num_leaves', 20, 500),
            'max_depth':         trial.suggest_int('max_depth', 2, 10),
            'n_estimators':      trial.suggest_int('n_estimators', 100, 3000),
            'learning_rate':     trial.suggest_float('learning_rate', 0.005, 0.3, log=True),

            'subsample':         trial.suggest_float('subsample', 0.5, 1.0),
            'subsample_freq':    trial.suggest_int('subsample_freq', 1, 10), 
            'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.5, 1.0),

            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100), 
            'reg_alpha':         trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda':        trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_split_gain':    trial.suggest_float('min_split_gain', 0.0, 1.0),

            'random_state': 42,
            'device': 'gpu',
            'verbose': -1,
            'eval_metric': 'mae'
        }
        
        model_lgbm = LGBMRegressor(**params_lgbm)
        model_lgbm.fit(X_train, y_train_fit, eval_set=[(X_val, y_val_fit)],
                callbacks=[early_stopping(stopping_rounds=100)])
        preds = model_lgbm.predict(X_val)
        preds = np.maximum(preds, 0)
        if target_log:
            preds = np.expm1(preds)
        
        wape_lgbm = wape(y_val, preds)
        
        return wape_lgbm

    study_lgbm = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study_lgbm.optimize(objective_lgbm, n_trials=30, show_progress_bar=True)

    print("Лучшие параметры:", study_lgbm.best_params)
    print("Лучший WAPE:", study_lgbm.best_value)
    
    return study_lgbm