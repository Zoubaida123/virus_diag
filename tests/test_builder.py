import pytest

from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.builder import VirusModelBuilder
from pipeline.trainer import Trainer
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem


def _model():
    return LogisticRegression(lr=0.1, epochs=1000)


def test_builder_builds_complete_system():
    system = (
        VirusModelBuilder()
        .set_dataset(Dataset())
        .set_preprocessing()
        .set_model(_model())
        .train_model()
        .set_evaluator()
        .build()
    )
    assert isinstance(system, VirusDiagnosisSystem)
    assert system.scaler is not None
    assert system.evaluate() >= 0.7
    assert system.diagnose([25, 39.2, 1, 1, 1, 1]) == "Infecté"
    assert system.diagnose([20, 36.6, 0, 0, 0, 0]) == "Sain"


def test_builder_steps_are_independent():
    b = VirusModelBuilder().set_dataset(Dataset()).set_preprocessing()
    assert b._scaler.mean is not None
    assert b._model is None


def test_builder_requires_dataset_before_preprocessing():
    with pytest.raises(ValueError):
        VirusModelBuilder().set_preprocessing()


def test_builder_requires_model_before_training():
    with pytest.raises(ValueError):
        VirusModelBuilder().set_dataset(Dataset()).train_model()


def test_build_fails_if_not_trained():
    b = VirusModelBuilder().set_dataset(Dataset()).set_preprocessing().set_model(_model())
    with pytest.raises(ValueError):
        b.build()


def test_trainer_uses_builder():
    system = Trainer(_model(), Dataset()).build_system()
    assert isinstance(system, VirusDiagnosisSystem)
