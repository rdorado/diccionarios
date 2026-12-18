from collections import Counter, defaultdict

import numpy as np

from sklearn.feature_extraction import DictVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def build_context_vectors(
    corpus,
    min_frequency=5,
    n_components=50,
    random_state=42
):
    """
    Build distributional word representations.

    Parameters
    ----------
    corpus : list[list[str]]
        Tokenised sentences.

    min_frequency : int
        Minimum frequency for a target word.

    n_components : int
        Maximum number of SVD dimensions.

    Returns
    -------
    words : list[str]
        Vocabulary.

    X : numpy.ndarray
        Word-context representations.
    """

    word_counts = Counter()

    for sentence in corpus:
        word_counts.update(sentence)

    vocabulary = sorted(
        word
        for word, count in word_counts.items()
        if count >= min_frequency
    )

    if len(vocabulary) < 2:
        raise ValueError(
            "At least two words must satisfy min_frequency"
        )

    vocabulary_set = set(vocabulary)

    contexts = defaultdict(Counter)

    for sentence in corpus:

        padded = ["<BOS>"] + sentence + ["<EOS>"]

        for i in range(1, len(padded) - 1):

            word = padded[i]

            if word not in vocabulary_set:
                continue

            left = padded[i - 1]
            right = padded[i + 1]

            contexts[word][f"L:{left}"] += 1
            contexts[word][f"R:{right}"] += 1

    # Each word is represented by a dictionary
    # of contextual feature counts.
    feature_dicts = [
        dict(contexts[word])
        for word in vocabulary
    ]

    vectorizer = DictVectorizer(sparse=True)

    X = vectorizer.fit_transform(feature_dicts)

    # Normalise each word's context distribution.
    row_sums = np.asarray(X.sum(axis=1)).ravel()

    X = X.multiply(
        1.0 / np.maximum(row_sums, 1.0)[:, None]
    ).tocsr()

    # Reduce dimensionality before Ward clustering.
    max_components = min(
        n_components,
        X.shape[0] - 1,
        X.shape[1] - 1
    )

    if max_components >= 1:

        svd = TruncatedSVD(
            n_components=max_components,
            random_state=random_state
        )

        X = svd.fit_transform(X)

    else:
        X = X.toarray()

    X = normalize(X)

    return vocabulary, X