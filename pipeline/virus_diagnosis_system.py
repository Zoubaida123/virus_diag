# pipeline/virus_diagnosis_system.py
"""Produit final du Design Pattern Builder : le système de diagnostic complet."""
from app.interface_clinique import ClinicalPredictor


class VirusDiagnosisSystem:
    """Objet final assemblé par VirusModelBuilder.

    Il regroupe tous les composants du pipeline IA :
    dataset, scaler, modèle entraîné, évaluateur et prédicteur clinique.
    """

    def __init__(self, dataset, scaler, model, evaluator, predictor=None):
        self.dataset = dataset
        self.scaler = scaler
        self.model = model
        self.evaluator = evaluator
        self.predictor = predictor or ClinicalPredictor(model, scaler)

    def evaluate(self):
        """Évalue le modèle sur le jeu de test (mis à l'échelle avec le scaler)."""
        _, X_test, _, y_test = self.dataset.get_train_test()
        if self.scaler is not None:
            X_test = self.scaler.transform(X_test)
        return self.evaluator.evaluate(X_test, y_test)

    def diagnose(self, patient_data):
        """Retourne le diagnostic : 'Infecté' ou 'Sain'."""
        return self.predictor.diagnose(patient_data)

    def diagnose_detail(self, patient_data):
        """Retourne le diagnostic, la probabilité et le seuil utilisé."""
        return self.predictor.diagnose_detail(patient_data)

    def __repr__(self):
        return (
            "VirusDiagnosisSystem("
            f"model={type(self.model).__name__}, "
            f"scaler={type(self.scaler).__name__ if self.scaler else None})"
        )
