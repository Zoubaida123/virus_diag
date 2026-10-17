# app/interface_clinique.py - VERSION FINALE EXAMEN
from pipeline.predictor import Predictor

class ClinicalPredictor(Predictor):
    def __init__(self, model_entraine, scaler=None):
        super().__init__(model_entraine, scaler)

    def diagnose(self, patient_data):
        label, proba = self.predict_label(patient_data)
        return label

    def diagnose_detail(self, patient_data):
        label, proba = self.predict_label(patient_data)
        return {"diagnostic": label, "probabilite": proba, "seuil": 0.5}