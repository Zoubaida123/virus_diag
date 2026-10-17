from utils.metrics import accuracy

class Evaluator:
    def __init__(self, model):
        self.model = model
    
    def evaluate(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy(y_test, preds)
        print(f"Accuracy: {acc*100:.2f}%")
        return acc