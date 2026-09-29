import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor, Pool
import json

def select_optimal_features(h: str, X_train, y_train, X_val, y_val, iterations=500):
    train_pool = Pool(X_train, y_train)
    val_pool = Pool(X_val, y_val)

    model = CatBoostRegressor(
        iterations=iterations,
        learning_rate=0.05,
        random_seed=42,
        verbose=False,
        thread_count=-1
    )

    summary = model.select_features(
        train_pool,
        eval_set=val_pool,
        features_for_select=list(X_train.columns),
        num_features_to_select=1,
        steps=20,
        algorithm='RecursiveByShapValues',
        train_final_model=False,
        plot=False
    )


    graph_data = summary['loss_graph']
    
    potential_keys = ['loss_values', 'set_0', 'main_set']
    actual_key = None
    for k in potential_keys:
        if k in graph_data:
            actual_key = k
            break
            
    if actual_key:
        losses = np.array(graph_data[actual_key])
    else:
        loss_key = [k for k in graph_data.keys() if k != 'removed_features_count'][0]
        losses = np.array(graph_data[loss_key])

    if 'removed_features_count' in graph_data:
        removed_counts = np.array(graph_data['removed_features_count'])
    else:
        removed_counts = np.array([])

    if len(losses) != len(removed_counts):
        total_features = X_train.shape[1]

        removed_counts = np.linspace(0, total_features - 1, len(losses)).astype(int)

    min_loss = np.min(losses)
    threshold = min_loss * 1.001

    best_step_idx = np.where(losses <= threshold)[0][0]
    best_removed_count = removed_counts[best_step_idx]
    
    total_features = X_train.shape[1]
    optimal_count = total_features - best_removed_count
    
    eliminated_features = summary['eliminated_features_names']

    features_to_remove = eliminated_features[:best_removed_count]
    selected_features = [f for f in X_train.columns if f not in features_to_remove]

    plt.figure(figsize=(10, 6))
    plt.plot(removed_counts, losses, 'b-o', label='Validation Loss')
    plt.axvline(x=best_removed_count, color='r', linestyle='--', 
                label=f'Optimal: {optimal_count} features')
    plt.title(f'Динамика ошибки ({h})')
    plt.xlabel('Количество удаленных признаков')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()
    
    with open(f'../models/metadata/selected_features_{h}.json', 'w') as f:
        json.dump(selected_features, f)

    print(f"Горизонт {h}: Оптимально оставить {len(selected_features)} признаков.")
    return selected_features