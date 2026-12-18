import pandas as pd

from evaluation.metrics import evaluate_clustering


def run_experiments(
    experiments,
    train_corpus,
    evaluation_words,
    gold_labels
):

    if len(evaluation_words) != len(gold_labels):
        raise ValueError(
            "Evaluation words and gold labels must have equal lengths"
        )

    results = []

    for experiment in experiments:

        name = experiment["name"]
        strategy = experiment["strategy"]

        print(f"\nRunning experiment: {name}")

        strategy.fit(train_corpus)

        predictions = strategy.predict(evaluation_words)

        if len(predictions) != len(evaluation_words):
            raise ValueError(
                f"{name}: incorrect number of predictions"
            )

        valid_indices = [
            i
            for i, label in enumerate(predictions)
            if label != -1
        ]

        coverage = len(valid_indices) / max(
            len(evaluation_words), 1
        )

        if len(valid_indices) < 2:
            print(
                f"Skipping {name}: insufficient coverage"
            )
            continue

        gold_valid = [
            gold_labels[i]
            for i in valid_indices
        ]

        predicted_valid = [
            predictions[i]
            for i in valid_indices
        ]

        scores = evaluate_clustering(
            gold_valid,
            predicted_valid
        )

        scores["Experiment"] = name
        scores["Coverage"] = coverage
        scores["Evaluated_words"] = len(valid_indices)

        results.append(scores)

        print(f"ARI: {scores['ARI']:.4f}")
        print(f"V-measure: {scores['V_measure']:.4f}")
        print(f"Coverage: {coverage:.4f}")

    if not results:
        raise RuntimeError(
            "No experiment produced enough predictions to evaluate"
        )

    return pd.DataFrame(results)