class Trainer:
    def __init__(self, model, dataset):
        self.model = model
        self.dataset = dataset

    def run(self):
        X_train, X_test, y_train, y_test = self.dataset.get_train_test()
        # preprocessing simple
        from utils.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        self.model.train(X_train, y_train)
        return self.model, scaler