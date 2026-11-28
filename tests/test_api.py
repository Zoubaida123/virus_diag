import app.api as api
from app.interface_clinique import ClinicalPredictor
from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.trainer import Trainer


def test_diagnose_endpoint():
    model, scaler = Trainer(LogisticRegression(lr=0.1, epochs=500), Dataset()).run()
    api.predictor = ClinicalPredictor(model, scaler)
    client = api.app.test_client()
    r = client.post("/diagnose", json={"patient_data": [25, 39.2, 1, 1, 1, 1]})
    assert r.status_code == 200
    assert r.get_json()["diagnostic"] in ("Infecté", "Sain")
