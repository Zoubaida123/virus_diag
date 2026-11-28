import numpy as np
from utils.metrics import accuracy, precision


def test_accuracy_perfect():
    y = np.array([0, 1, 1, 0])
    assert accuracy(y, np.array([0.1, 0.9, 0.8, 0.2])) == 1.0


def test_accuracy_half():
    y = np.array([0, 1, 1, 0])
    assert accuracy(y, np.array([0.9, 0.9, 0.2, 0.2])) == 0.5


def test_precision_no_positive_prediction():
    assert precision(np.array([1, 0]), np.array([0.1, 0.2])) == 0
