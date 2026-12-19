import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.semi_supervised import LabelSpreading


class HybridWardNounStrategy:
  """Clusters candidate words with Ward linkage and scores clusters by syntactic anchor density."""

  def __init__(self, n_clusters=30, noun_threshold=0.25):
    self.n_clusters = n_clusters
    self.noun_threshold = noun_threshold
    self.cluster_model = AgglomerativeClustering(
        n_clusters=n_clusters, linkage="ward"
    )
    self.cluster_scores = {}

  def fit_predict_scores(self, X_features):
    # X_features: [SVD_dims ..., left_anchor, right_boundary, verbal_penalty]
    svd_part = X_features[:, :-3]
    ratios = X_features[:, -3:]

    # Net syntactic noun score per word
    word_anchor_score = ratios[:, 0] + 0.5 * ratios[:, 1] - ratios[:, 2]

    cluster_ids = self.cluster_model.fit_predict(svd_part)
    scores = np.zeros(len(X_features), dtype=np.float64)

    for cid in range(self.n_clusters):
      mask = cluster_ids == cid
      if np.any(mask):
        c_score = np.mean(word_anchor_score[mask])
        self.cluster_scores[cid] = c_score
        scores[mask] = c_score

    preds = (scores >= self.noun_threshold).astype(int)
    return preds, scores


class SeededLabelSpreadingStrategy:
  """Selects high-confidence positive/negative syntactic seeds and propagates over the SVD graph."""

  def __init__(self, pos_quantile=0.85, neg_quantile=0.85, prob_threshold=0.5):
    self.pos_quantile = pos_quantile
    self.neg_quantile = neg_quantile
    self.prob_threshold = prob_threshold
    self.model = LabelSpreading(
        kernel="knn", n_neighbors=15, alpha=0.2, max_iter=100
    )

  def fit_predict_scores(self, X_features):
    ratios = X_features[:, -3:]
    noun_signal = ratios[:, 0] + 0.5 * ratios[:, 1] - ratios[:, 2]
    verb_signal = ratios[:, 2] - ratios[:, 0]

    pos_cut = np.quantile(noun_signal, self.pos_quantile)
    neg_cut = np.quantile(verb_signal, self.neg_quantile)

    # -1 = unlabeled, 1 = noun seed, 0 = non-noun seed
    y_seed = np.full(len(X_features), -1, dtype=int)
    y_seed[noun_signal >= pos_cut] = 1
    y_seed[(verb_signal >= neg_cut) & (noun_signal < pos_cut)] = 0

    self.model.fit(X_features, y_seed)
    probs = self.model.label_distributions_[:, 1]
    preds = (probs >= self.prob_threshold).astype(int)
    return preds, probs