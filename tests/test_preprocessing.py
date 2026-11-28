import numpy as np
from utils.preprocessing import StandardScaler


def test_scaler_mean_zero_std_one():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    Xs = StandardScaler().fit_transform(X)
    assert np.allclose(Xs.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(Xs.std(axis=0), 1, atol=1e-6)
