from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.trainer import Trainer
from app.interface_clinique import ClinicalPredictor

dataset = Dataset()
trainer = Trainer(LogisticRegression(lr=0.1, epochs=1000), dataset)
model, scaler = trainer.run()

predictor = ClinicalPredictor(model, scaler)

# Test 1 patient : [age, fievre, toux, fatigue, courbatures, contact]
print(predictor.diagnose([25, 39.2, 1, 1, 1, 1])) # -> Infecté
print(predictor.diagnose([20, 36.6, 0, 0, 0, 0])) # -> Sain