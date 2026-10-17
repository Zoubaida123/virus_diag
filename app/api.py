from flask import Flask, request, jsonify
from .interface_clinique import ClinicalPredictor
# from core.logistic_regression import LogisticRegression (modèle chargé)
app = Flask(__name__)
predictor = None # à initialiser avec modèle chargé

@app.route('/diagnose', methods=['POST'])
def diagnose_api():
    data = request.json['patient_data']
    result = predictor.diagnose(data)
    return jsonify({'diagnostic': result})