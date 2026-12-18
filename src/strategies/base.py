from abc import ABC, abstractmethod


class AcquisitionStrategy(ABC):

    @abstractmethod
    def fit(self, corpus):
        """
        Learn from unannotated word sequences.
        """
        pass

    @abstractmethod
    def predict(self, words):
        """
        Return a category assignment for each word.
        """
        pass