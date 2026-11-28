from core.dataset import Dataset


def test_dataset_shapes():
    X, y = Dataset().get_features_labels()
    assert X.shape[1] == 6
    assert len(X) == len(y) > 0


def test_labels_binary():
    _, y = Dataset().get_features_labels()
    assert set(y) <= {0, 1}


def test_train_test_split():
    X_train, X_test, y_train, y_test = Dataset().get_train_test(test_size=0.2)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_test) > 0
