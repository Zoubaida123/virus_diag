# pipeline/predictor.py
import numpy as np

class Predictor:
    """Pipeline Predictor - générique, fonctionne avec n'importe quel modèle"""
    def __init__(self, model, scaler=None):
        self.model = model
        self.scaler = scaler

    def predict_proba(self, patient_data):
        X = np.array(patient_data)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.scaler:
            X = self.scaler.transform(X)
        return self.model.predict(X)

    def predict_label(self, patient_data, threshold=0.5):
        proba = self.predict_proba(patient_data)[0]
        label = "Infecté" if proba >= threshold else "Sain"
        return label, float(proba)