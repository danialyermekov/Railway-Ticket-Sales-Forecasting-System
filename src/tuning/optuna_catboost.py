import optuna
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error
import numpy as np
from metrics.wape import wape
import optuna
import logging
optuna.logging.set_verbosity(optuna.logging.INFO)

def catboost_tuning(X_train, y_train, X_val, y_val, target_log: bool = False, cat_features: list =None ):
    
    if target_log:
        y_train_fit = np.log1p(y_train)
        y_val_fit = np.log1p(y_val)
    else:
        y_train_fit = y_train
        y_val_fit = y_val
    
    def objective_catboost(trial):
        bootstrap_type = trial.suggest_categorical('bootstrap_type', ['Bayesian', 'Bernoulli', 'MVS'])

        params = {
            'iterations': 4000, 
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.2, log=True),
            'depth': trial.suggest_int('depth', 4, 10), 
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
            'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
            'border_count': trial.suggest_int('border_count', 32, 128),
            'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 100),
            'simple_ctr': trial.suggest_categorical('simple_ctr', ['Borders', 'Buckets']),
            'leaf_estimation_iterations': trial.suggest_int('leaf_estimation_iterations', 1, 10),

            'boosting_type': 'Plain', 
            'bootstrap_type': bootstrap_type,
            'loss_function': 'MAE', 
            'eval_metric': 'MAE',
            
            'random_seed': 42,
            'verbose': False,
            'task_type': 'GPU'
        }
        loss = trial.suggest_categorical('loss_function', ['MAE', 'RMSE', 'Huber', 'Quantile'])


        if loss == 'Huber':
            delta = trial.suggest_float('huber_delta', 0.5, 5.0)
            params['loss_function'] = f'Huber:delta={delta}'
            params['eval_metric'] = f'Huber:delta={delta}'
        elif loss == 'Quantile':
            alpha = trial.suggest_float('quantile_alpha', 0.4, 0.6)
            params['loss_function'] = f'Quantile:alpha={alpha}'
            params['eval_metric'] = f'Quantile:alpha={alpha}'
        else:
            params['loss_function'] = loss
            params['eval_metric'] = loss
            
        if bootstrap_type == 'Bayesian':
            params['bagging_temperature'] = trial.suggest_float('bagging_temperature', 0, 10)
        elif bootstrap_type == 'Bernoulli':
            params['subsample'] = trial.suggest_float('subsample', 0.5, 1.0)
        
        fit_params = {
            'eval_set': (X_val, y_val_fit),
            'early_stopping_rounds': 50
        }
        if cat_features:
            fit_params['cat_features'] = cat_features
            for col in cat_features:
                X_train[col] = X_train[col].astype(str)
                X_val[col] = X_val[col].astype(str)
            
        model = CatBoostRegressor(**params)

        model.fit(
            X_train, y_train_fit, **fit_params
        )

        trial.set_user_attr("best_iteration", model.get_best_iteration())

        preds = model.predict(X_val)
        preds = np.maximum(preds, 0)

        if target_log:
            preds = np.expm1(preds)
        
        wape_cat = wape(y_val, preds)
        return wape_cat

    study_catboost = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study_catboost.optimize(objective_catboost, n_trials=30, show_progress_bar=True)

    print("Лучшие параметры:", study_catboost.best_params)
    print("Лучший WAPE:", study_catboost.best_value)
    print('Количество итераций', study_catboost.best_trial.user_attrs['best_iteration'])
    
    return study_catboost