from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class HybridSyntacticVectorizer:

  def __init__(
      self,
      window_offsets=(-2, -1, 1, 2),
      svd_dim=64,
      min_word_freq=5,
      min_suffix_len=2,
      max_suffix_len=6,
  ):
    self.window_offsets = window_offsets
    self.svd_dim = svd_dim
    self.min_word_freq = min_word_freq
    self.min_suffix_len = min_suffix_len
    self.max_suffix_len = max_suffix_len

    self.vocab = {}
    self.idx_to_word = []
    self.word_vectors = None
    self.syntactic_ratios = None
    self.suffix_vec_centroids = {}
    self.suffix_ratio_centroids = {}
    self.global_vec_centroid = None
    self.global_ratio_centroid = None

  def _context_key(self, token, tag, offset):
    if tag and tag != "UNK":
      return f"TAG:{tag}_{offset}"
    return f"WORD:{token.lower()}_{offset}"

  def fit(self, sentences):
    """
        sentences: list of list of (token, partial_tag) tuples
        """
    word_counts = Counter()
    for sent in sentences:
      for tok, _ in sent:
        word_counts[tok.lower()] += 1

    # Build target vocabulary above frequency threshold
    self.idx_to_word = sorted(
        [w for w, c in word_counts.items() if c >= self.min_word_freq]
    )
    self.vocab = {w: i for i, w in enumerate(self.idx_to_word)}
    V = len(self.idx_to_word)

    # Collect co-occurrences and explicit syntactic boundary counts
    cooc_counts = defaultdict(Counter)
    context_vocab = {}
    anchor_counts = np.zeros(
        (V, 3), dtype=np.float64
    )  # [left_anchor, right_boundary, verbal_penalty]
    total_occ = np.zeros(V, dtype=np.float64)

    for sent in sentences:
      n = len(sent)
      for i, (tok, tag) in enumerate(sent):
        w = tok.lower()
        if w not in self.vocab:
          continue
        w_idx = self.vocab[w]
        total_occ[w_idx] += 1

        # Explicit syntactic boundary indicators
        prev_tag = sent[i - 1][1] if i > 0 else "BOS"
        next_tag = sent[i + 1][1] if i + 1 < n else "EOS"

        if prev_tag in {"DET", "ADP"}:
          anchor_counts[w_idx, 0] += 1  # Boosts nouns & pre-nominal ADJ
        if next_tag in {"ADP", "VERB", "AUX", "PUNCT", "EOS"}:
          anchor_counts[w_idx, 1] += (
              1  # Separates head nouns from pre-nominal ADJ
          )
        if prev_tag in {"AUX", "PART"}:
          anchor_counts[w_idx, 2] += 1  # Penalizes verbs/infinitives

        # Context window co-occurrences
        for offset in self.window_offsets:
          j = i + offset
          if 0 <= j < n:
            ctx_tok, ctx_tag = sent[j]
            ckey = self._context_key(ctx_tok, ctx_tag, offset)
            if ckey not in context_vocab:
              context_vocab[ckey] = len(context_vocab)
            cooc_counts[w_idx][context_vocab[ckey]] += 1

    # Compute smoothed syntactic ratios
    self.syntactic_ratios = anchor_counts / (total_occ[:, None] + 1.0)

    # Build PPMI sparse matrix
    C = len(context_vocab)
    mat = lil_matrix((V, C), dtype=np.float64)
    for w_idx, ctx_dict in cooc_counts.items():
      for c_idx, val in ctx_dict.items():
        mat[w_idx, c_idx] = val
    mat = mat.tocsr()

    total_sum = mat.sum()
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    col_sums = np.asarray(mat.sum(axis=0)).ravel()

    coo = mat.tocoo()
    pmi_data = np.log(
        (coo.data * total_sum)
        / (row_sums[coo.row] * col_sums[coo.col] + 1e-12)
        + 1e-12
    )
    ppmi_data = np.maximum(0.0, pmi_data)
    ppmi_mat = lil_matrix((V, C), dtype=np.float64)
    ppmi_mat[coo.row, coo.col] = ppmi_data

    # Truncated SVD + L2 Normalization
    k = min(self.svd_dim, V - 1, C - 1)
    svd = TruncatedSVD(n_components=k, random_state=42)
    self.word_vectors = normalize(svd.fit_transform(ppmi_mat.tocsr()))

    # Precompute OOV suffix centroids
    self._build_suffix_centroids()
    return self

  def _build_suffix_centroids(self):
    suffix_vecs = defaultdict(list)
    suffix_ratios = defaultdict(list)

    for idx, word in enumerate(self.idx_to_word):
      for length in range(self.min_suffix_len, self.max_suffix_len + 1):
        if len(word) > length:
          suf = word[-length:]
          suffix_vecs[suf].append(self.word_vectors[idx])
          suffix_ratios[suf].append(self.syntactic_ratios[idx])

    for suf, vecs in suffix_vecs.items():
      self.suffix_vec_centroids[suf] = normalize(
          np.mean(vecs, axis=0, keepdims=True)
      )[0]
      self.suffix_ratio_centroids[suf] = np.mean(suffix_ratios[suf], axis=0)

    self.global_vec_centroid = normalize(
        np.mean(self.word_vectors, axis=0, keepdims=True)
    )[0]
    self.global_ratio_centroid = np.mean(self.syntactic_ratios, axis=0)

  def transform_words(self, words):
    """Returns concatenated [SVD_vector || syntactic_ratios] and OOV mask."""
    features = []
    is_oov = []

    for tok in words:
      w = tok.lower()
      if w in self.vocab:
        idx = self.vocab[w]
        vec = self.word_vectors[idx]
        rat = self.syntactic_ratios[idx]
        is_oov.append(False)
      else:
        vec, rat = self._fallback_oov(w)
        is_oov.append(True)
      features.append(np.concatenate([vec, rat]))

    return np.vstack(features), np.array(is_oov, dtype=bool)

  def _fallback_oov(self, word):
    for length in range(self.max_suffix_len, self.min_suffix_len - 1, -1):
      if len(word) > length:
        suf = word[-length:]
        if suf in self.suffix_vec_centroids:
          return self.suffix_vec_centroids[suf], self.suffix_ratio_centroids[suf]
    return self.global_vec_centroid, self.global_ratio_centroid