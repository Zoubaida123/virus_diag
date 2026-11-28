import numpy as np
from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from app.interface_clinique import ClinicalPredictor


def _trained():
    return Trainer(LogisticRegression(lr=0.1, epochs=1000), Dataset()).run()


def test_predict_in_unit_interval():
    model, scaler = _trained()
    X, _ = Dataset().get_features_labels()
    p = model.predict(scaler.transform(X))
    assert np.all((p >= 0) & (p <= 1))


def test_accuracy_threshold():
    model, scaler = _trained()
    _, X_test, _, y_test = Dataset().get_train_test()
    acc = Evaluator(model).evaluate(scaler.transform(X_test), y_test)
    assert acc >= 0.7


def test_clinical_diagnosis():
    model, scaler = _trained()
    predictor = ClinicalPredictor(model, scaler)
    assert predictor.diagnose([25, 39.2, 1, 1, 1, 1]) == "Infecté"
    assert predictor.diagnose([20, 36.6, 0, 0, 0, 0]) == "Sain"
    detail = predictor.diagnose_detail([25, 39.2, 1, 1, 1, 1])
    assert 0 <= detail["probabilite"] <= 1
