import numpy as np

def wape(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    numerator = np.sum(np.abs(y_true - y_pred))
    denominator = np.sum(y_true)

    if denominator == 0:
        return 0.0
        
    return numerator / denominator