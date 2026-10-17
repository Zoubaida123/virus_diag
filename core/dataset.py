import pandas as pd
from sklearn.model_selection import train_test_split

class Dataset:
    def __init__(self, path='data/patient_data.csv'):
        self.df = pd.read_csv(path)
    
    def get_features_labels(self):
        X = self.df.drop('infecte', axis=1).values
        y = self.df['infecte'].values
        return X, y

    def get_train_test(self, test_size=0.2):
        X, y = self.get_features_labels()
        return train_test_split(X, y, test_size=test_size, random_state=42)