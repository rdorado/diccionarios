from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score
)


def evaluate_clustering(gold_labels, predicted_labels):

    if len(gold_labels) != len(predicted_labels):
        raise ValueError(
            "Gold and predicted labels must have equal lengths"
        )

    if len(gold_labels) < 2:
        raise ValueError(
            "At least two evaluation examples are required"
        )

    return {
        "ARI": adjusted_rand_score(
            gold_labels, predicted_labels
        ),
        "AMI": adjusted_mutual_info_score(
            gold_labels, predicted_labels
        ),
        "V_measure": v_measure_score(
            gold_labels, predicted_labels
        ),
        "Homogeneity": homogeneity_score(
            gold_labels, predicted_labels
        ),
        "Completeness": completeness_score(
            gold_labels, predicted_labels
        )
    }