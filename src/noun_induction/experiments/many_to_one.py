from collections import Counter, defaultdict
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
    precision_recall_fscore_support,
)
from experiments import many_to_one
import pandas as pd

def run_many_to_one_experiments(experiments, train_corpus, evaluation_words, gold_labels):
    """
    Mirrors many_to_many.run_experiments() using many_to_one.evaluate_strategy().
    
    Args:
        experiments: dict mapping experiment_name -> AcquisitionStrategy instance
        train_corpus: unannotated sentences passed to strategy.fit()
        evaluation_words: list of words passed to strategy.predict()
        gold_labels: list of ground-truth POS tags aligned with evaluation_words
    """
    all_results = []

    for experiment in experiments:

        name = experiment["name"]
        strategy = experiment["strategy"]

        # 1. Train the strategy
        strategy.fit(train_corpus)

        # 2. Get raw cluster IDs for evaluation_words
        pred_clusters = strategy.predict(evaluation_words)

        # 3. Evaluate with Many-to-One Noun mapping + Multi-cluster metrics
        metrics = many_to_one.evaluate_strategy(
            experiment_name=name,
            y_true_tags=gold_labels,
            y_pred_clusters=pred_clusters,
        )
        all_results.append(metrics)

    # Sort by Noun_F1 descending (matching your ranked results table)
    df = pd.DataFrame(all_results).sort_values(by="Noun_F1", ascending=False)
    return df

def evaluate_strategy(
    experiment_name,
    y_true_tags,
    y_pred_clusters,
    noun_tag_prefixes=("NN", "NOUN"),
):
    """
    Evaluates any AcquisitionStrategy returning integer cluster IDs (-1 for OOV).

    Computes:
      1. Multi-cluster partition metrics (ARI, AMI, V-Measure, Homogeneity, Completeness)
      2. Many-to-One mapped Binary Noun metrics (Noun_P, Noun_R, Noun_F1)
    """
    total_tokens = len(y_true_tags)
    valid_pairs = [
        (true_t, pred_c)
        for true_t, pred_c in zip(y_true_tags, y_pred_clusters)
        if pred_c != -1 and pred_c is not None
    ]

    evaluated_count = len(valid_pairs)
    coverage = evaluated_count / total_tokens if total_tokens > 0 else 0.0

    if evaluated_count == 0:
        return {"Experiment": experiment_name, "Coverage": 0.0, "Evaluated_words": 0}

    y_true = [t for t, _ in valid_pairs]
    y_pred = [c for _, c in valid_pairs]

    # --- Track 1: Multi-Cluster Syntactic Partition Metrics ---
    ari = adjusted_rand_score(y_true, y_pred)
    ami = adjusted_mutual_info_score(y_true, y_pred)
    v_meas = v_measure_score(y_true, y_pred)
    homog = homogeneity_score(y_true, y_pred)
    compl = completeness_score(y_true, y_pred)

    # --- Track 2: Many-to-One Binary Noun Extraction Metrics ---
    # Normalize gold tags to binary: 1 = NOUN, 0 = OTHER
    def is_noun_tag(tag):
        return any(str(tag).upper().startswith(p) for p in noun_tag_prefixes)

    y_true_bin = [1 if is_noun_tag(t) else 0 for t in y_true]

    # Map each induced cluster c to its majority gold class (Many-to-One standard)
    cluster_tag_counts = defaultdict(Counter)
    for t_bin, c in zip(y_true_bin, y_pred):
        cluster_tag_counts[c][t_bin] += 1

    noun_clusters = {
        c
        for c, counts in cluster_tag_counts.items()
        if counts[1] > counts[0]  # Majority of tokens in cluster c are gold NOUNs
    }

    y_pred_bin = [1 if c in noun_clusters else 0 for c in y_pred]
    noun_p, noun_r, noun_f1, _ = precision_recall_fscore_support(
        y_true_bin, y_pred_bin, average="binary", zero_division=0
    )

    return {
        "Experiment": experiment_name,
        "Noun_F1": round(noun_f1, 4),
        "Noun_P": round(noun_p, 4),
        "Noun_R": round(noun_r, 4),
        "ARI": round(ari, 4),
        "AMI": round(ami, 4),
        "V_measure": round(v_meas, 4),
        "Homogeneity": round(homog, 4),
        "Completeness": round(compl, 4),
        "Coverage": round(coverage, 4),
        "Evaluated_words": evaluated_count,
    }