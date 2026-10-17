from abc import ABC, abstractmethod
import numpy as np

class Model(ABC):
    @abstractmethod
    def predict(self, X):
        pass
    
    @abstractmethod
    def train(self, X, y):
        pass