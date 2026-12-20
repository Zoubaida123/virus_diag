# pipeline/builder.py
"""Design Pattern Builder pour la construction du pipeline IA virus_diag."""
from core.dataset import Dataset
from pipeline.evaluator import Evaluator
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem
from utils.preprocessing import StandardScaler


class VirusModelBuilder:
    """Builder : construit pas à pas un VirusDiagnosisSystem complet.

    Ordre des étapes :
        1. set_dataset()        -> source de données
        2. set_preprocessing()  -> scaler (ajusté sur le train uniquement)
        3. set_model()          -> modèle de ML
        4. train_model()        -> entraînement
        5. set_evaluator()      -> évaluation
        6. build()              -> produit final

    Chaque étape retourne `self` (interface fluide) et peut être testée seule.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Remet le builder à zéro pour construire un nouveau système."""
        self._dataset = None
        self._scaler = None
        self._model = None
        self._evaluator = None
        self._split = None  # (X_train, X_test, y_train, y_test)
        self._trained = False
        return self

    # --- Étape 1 : données -------------------------------------------------
    def set_dataset(self, dataset=None):
        self._dataset = dataset if dataset is not None else Dataset()
        self._split = self._dataset.get_train_test()
        return self

    # --- Étape 2 : prétraitement -------------------------------------------
    def set_preprocessing(self, scaler=None):
        self._require(self._split, "set_dataset() doit être appelé avant set_preprocessing()")
        self._scaler = scaler if scaler is not None else StandardScaler()
        X_train = self._split[0]
        self._scaler.fit(X_train)
        return self

    # --- Étape 3 : modèle --------------------------------------------------
    def set_model(self, model):
        self._model = model
        return self

    # --- Étape 4 : entraînement --------------------------------------------
    def train_model(self):
        self._require(self._split, "set_dataset() doit être appelé avant train_model()")
        self._require(self._model, "set_model() doit être appelé avant train_model()")
        X_train, _, y_train, _ = self._split
        if self._scaler is not None:
            X_train = self._scaler.transform(X_train)
        self._model.train(X_train, y_train)
        self._trained = True
        return self

    # --- Étape 5 : évaluation ----------------------------------------------
    def set_evaluator(self, evaluator=None):
        self._require(self._model, "set_model() doit être appelé avant set_evaluator()")
        self._evaluator = evaluator if evaluator is not None else Evaluator(self._model)
        return self

    # --- Produit final -----------------------------------------------------
    def build(self):
        self._require(self._dataset, "dataset manquant : appelez set_dataset()")
        self._require(self._model, "modèle manquant : appelez set_model()")
        if not self._trained:
            raise ValueError("modèle non entraîné : appelez train_model()")
        if self._evaluator is None:
            self.set_evaluator()
        system = VirusDiagnosisSystem(
            dataset=self._dataset,
            scaler=self._scaler,
            model=self._model,
            evaluator=self._evaluator,
        )
        self.reset()
        return system

    @staticmethod
    def _require(component, message):
        if component is None:
            raise ValueError(message)
