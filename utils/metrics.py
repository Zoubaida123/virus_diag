import numpy as np

def accuracy(y_true, y_pred):
    y_pred = (np.array(y_pred) >= 0.5).astype(int)
    return (y_true == y_pred).mean()

def precision(y_true, y_pred):
    y_pred = (np.array(y_pred) >= 0.5).astype(int)
    tp = ((y_pred==1)&(y_true==1)).sum()
    return tp / (y_pred==1).sum() if (y_pred==1).sum()>0 else 0