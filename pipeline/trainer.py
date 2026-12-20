# pipeline/trainer.py
from pipeline.builder import VirusModelBuilder


class Trainer:
    """Orchestre la construction du pipeline via VirusModelBuilder."""

    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def build_system(self):
        """Construit et retourne le VirusDiagnosisSystem complet."""
        return (
            VirusModelBuilder()
            .set_dataset(self.dataset)
            .set_preprocessing()
            .set_model(self.model)
            .train_model()
            .set_evaluator()
            .build()
        )

    def run(self):
        """Compatibilité : retourne (modèle entraîné, scaler)."""
        system = self.build_system()
        return system.model, system.scaler
