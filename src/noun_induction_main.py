from pathlib import Path

import pandas as pd

from strategies.ward import WardStrategy
from strategies.brown import BrownClusteringNounStrategy
from strategies.frame import FrequentFrameNounStrategy
from strategies.hmmgibs import BayesianHMMNounStrategy
from strategies.ppmiward import PPMISVDWardStrategy
from experiments import many_to_many
from experiments import many_to_one

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

TRAIN_FILE = DATA_DIR / "train.conllu"
DEV_FILE = DATA_DIR / "dev.conllu"
TEST_FILE = DATA_DIR / "test.conllu"

RESULTS_FILE = RESULTS_DIR / "experiments.csv"

MIN_WORD_FREQUENCY = 5


# --------------------------------------------------
# Corpus loading
# --------------------------------------------------

def load_conllu(filepath):
    """
    Load a CoNLL-U corpus.

    Returns:
        sentences: list of tokenised sentences
        annotations: list of (word, POS) pairs

    POS labels are returned separately and must
    not be passed to unsupervised learning methods.
    """

    sentences = []
    annotations = []
    current_sentence = []

    with open(filepath, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = []
                continue

            if line.startswith("#"):
                continue

            fields = line.split("\t")

            if len(fields) != 10:
                continue

            token_id = fields[0]

            # Ignore multiword-token ranges and empty nodes.
            if not token_id.isdigit():
                continue

            word = fields[1].lower()
            pos = fields[3]

            current_sentence.append(word)

            annotations.append((word, pos))

    if current_sentence:
        sentences.append(current_sentence)

    return sentences, annotations


# --------------------------------------------------
# Gold reference labels
# --------------------------------------------------

def build_gold_labels(annotations, min_frequency=5):
    """
    Assign each word type its most frequent POS tag.

    This establishes a type-level evaluation target.
    Ambiguous word types are represented by their
    majority POS category.
    """

    from collections import Counter, defaultdict

    word_tags = defaultdict(Counter)

    for word, pos in annotations:
        word_tags[word][pos] += 1

    gold = {}

    for word, counts in word_tags.items():

        frequency = sum(counts.values())

        if frequency < min_frequency:
            continue

        majority_tag = counts.most_common(1)[0][0]

        gold[word] = majority_tag

    return gold


# --------------------------------------------------
# Define experiments
# --------------------------------------------------

def create_experiments():

    experiments = []

    for n_clusters in [5, 10, 15, 20, 30, 40]:

        experiments.append({
            "name": f"ward_k{n_clusters}",
            "strategy": WardStrategy(
                n_clusters=n_clusters
            )
        })

    for n_clusters in [5, 10, 15, 20, 30, 40]:

        experiments.append({
            "name": f"brown_k{n_clusters}",
            "strategy": BrownClusteringNounStrategy(
                num_clusters=n_clusters
            )
        })

    # 1. Pure PPMI without SVD or suffixes (direct comparison against raw-count Ward)
    experiments.append({
        "name": f"ppmi_ward_k20",
        "strategy": PPMISVDWardStrategy(
            num_clusters=20, svd_components=0, include_suffixes=False
        )
    })

    # 2. PPMI + SVD smoothing (handles sparse contexts on your 673-word eval set)
    experiments.append({
        "name": f"ppmi_svd30_ward_k20",
        "strategy": PPMISVDWardStrategy(
            num_clusters=20, svd_components=30, include_suffixes=False
        )
    })

    # 3. PPMI + SVD + Character Suffixes (syntactic + morphological cues
    experiments.append({
        "name": f"ppmi_svd30_suf_ward_k20",
        "strategy": PPMISVDWardStrategy(
            num_clusters=20, svd_components=30, include_suffixes=True, suffix_weight=0.5
        )
    })

    experiments.append({
        "name": f"ppmi_svd30_suf_ward_k30",
        "strategy": PPMISVDWardStrategy(
            num_clusters=30, svd_components=30, include_suffixes=True, suffix_weight=0.5
        )
    })

    experiments.append({
        "name": f"frame",
        "strategy": FrequentFrameNounStrategy(
            seed_nouns=["dog", "car", "book"]
        )
    })

    experiments.append({
        "name": f"hmmgibs",
        "strategy": BayesianHMMNounStrategy()
    });

    
    return experiments


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 60)
    print("UNSUPERVISED NOUN ACQUISITION")
    print("Experimental Framework")
    print("=" * 60)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # 1. Load corpus
    # ----------------------------------------------

    print("\nLoading corpus...")

    train_sentences, _ = load_conllu(TRAIN_FILE)
    dev_sentences, dev_annotations = load_conllu(DEV_FILE)
    test_sentences, test_annotations = load_conllu(TEST_FILE)

    print(f"Training sentences: {len(train_sentences)}")
    print(f"Development sentences: {len(dev_sentences)}")
    print(f"Test sentences: {len(test_sentences)}")

    # ----------------------------------------------
    # 2. Prepare evaluation data
    # ----------------------------------------------

    print("\nPreparing evaluation labels...")

    dev_gold = build_gold_labels(
        dev_annotations,
        min_frequency=MIN_WORD_FREQUENCY
    )

    test_gold = build_gold_labels(
        test_annotations,
        min_frequency=MIN_WORD_FREQUENCY
    )

    print(f"Development vocabulary: {len(dev_gold)}")
    print(f"Test vocabulary: {len(test_gold)}")

    # ----------------------------------------------
    # 3. Create strategies
    # ----------------------------------------------

    print("\nCreating experiments...")

    experiments = create_experiments()

    for experiment in experiments:
        print(" ", experiment["name"])

    # ----------------------------------------------
    # 4. Run experiments on development set
    # ----------------------------------------------

    print("\nRunning experiments...")

    evaluation_words = sorted(dev_gold.keys())

    gold_labels = [
        dev_gold[word]
        for word in evaluation_words
    ]

    '''
    results = many_to_many.run_experiments(
        experiments=experiments,
        train_corpus=train_sentences,
        evaluation_words=evaluation_words,
        gold_labels=gold_labels
    )
    '''

    results = many_to_one.run_many_to_one_experiments(
        experiments=experiments,
        train_corpus=train_sentences,
        evaluation_words=evaluation_words,
        gold_labels=gold_labels
    )

    # ----------------------------------------------
    # 5. Compare results
    # ----------------------------------------------

    results = results.sort_values(
        by="ARI",
        ascending=False
    )

    print("\nEXPERIMENT RESULTS")
    print("=" * 60)

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    # ----------------------------------------------
    # 6. Save results
    # ----------------------------------------------

    results.to_csv(
        RESULTS_FILE,
        index=False
    )

    print(f"\nResults saved to: {RESULTS_FILE}")

    # ----------------------------------------------
    # 7. Best strategy
    # ----------------------------------------------

    best = results.iloc[0]

    print("\nBEST STRATEGY")
    print("=" * 60)

    print(f"Experiment: {best['Experiment']}")
    print(f"ARI: {best['ARI']:.4f}")
    print(f"V-measure: {best['V_measure']:.4f}")
    print(f"Coverage: {best['Coverage']:.4f}")

    print("\nFinished.")

    # Test labels remain untouched.
    # Use them only for final evaluation after
    # selecting a strategy on development data.


if __name__ == "__main__":
    main()