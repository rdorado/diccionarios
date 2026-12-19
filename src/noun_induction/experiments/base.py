from abc import ABC, abstractmethod


class Runner(ABC):

    @abstractmethod
    def run_experiments(
        self,
        experiments,
        train_corpus,
        evaluation_words,
        gold_labels
    ):
        """
        Run a series of experiments on the provided training corpus and evaluation words, comparing the predicted labels against the gold labels.
        """
