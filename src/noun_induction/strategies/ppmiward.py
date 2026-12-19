from collections import Counter, defaultdict
import math
import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from strategies.base import AcquisitionStrategy



class PPMISVDWardStrategy(AcquisitionStrategy):
    def __init__(
        self,
        num_clusters=20,
        min_freq=2,
        max_contexts=1500,
        window_size=1,
        cds_alpha=0.75,
        svd_components=50,
        include_suffixes=True,
        suffix_weight=0.5,
        random_state=42,
    ):
        """
        Args:
            num_clusters: Number of Ward clusters (K).
            min_freq: Minimum token frequency to include a word in the vocabulary.
            max_contexts: Top-N most frequent distributional context features kept.
            window_size: Directional context window (1 = immediate left/right bigrams;
                         2 = left/right 1 and 2 positions).
            cds_alpha: Context Distribution Smoothing exponent (0.75 dampens rare-context spikes).
            svd_components: Number of Truncated SVD dimensions (None or 0 disables SVD).
            include_suffixes: Appends L2-normalized character suffix features (2–4 chars).
            suffix_weight: Relative scaling weight for morphological suffix block.
            random_state: Random seed for TruncatedSVD.
        """
        self.num_clusters = num_clusters
        self.min_freq = min_freq
        self.max_contexts = max_contexts
        self.window_size = window_size
        self.cds_alpha = cds_alpha
        self.svd_components = svd_components
        self.include_suffixes = include_suffixes
        self.suffix_weight = suffix_weight
        self.random_state = random_state

        self.word_to_cluster = {}

    def _prepare_sequences(self, corpus):
        if isinstance(corpus, str):
            raw_sents = [
                re.findall(r"\b[a-z]+\b", s.lower())
                for s in re.split(r"[.!?]+", corpus)
            ]
        else:
            raw_sents = [
                [w.lower() for w in sent if w.isalpha()] for sent in corpus
            ]
        return [s for s in raw_sents if len(s) >= 2]

    def _build_ppmi_matrix(self, sequences):
        """Constructs a sparse L2-normalized PPMI matrix over directional contexts."""
        word_counts = Counter(w for sent in sequences for w in sent)
        vocab = sorted([w for w, c in word_counts.items() if c >= self.min_freq])
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        if len(vocab) == 0:
            return vocab, None

        # 1. Collect directional context co-occurrences: e.g. ('L1', 'the'), ('R1', 'is')
        cooc = defaultdict(Counter)
        ctx_freq = Counter()

        for sent in sequences:
            padded = (
                ["<BOS>"] * self.window_size
                + sent
                + ["<EOS>"] * self.window_size
            )
            for i in range(self.window_size, len(padded) - self.window_size):
                w = padded[i]
                w_idx = word_to_idx.get(w)
                if w_idx is None:
                    continue

                for offset in range(1, self.window_size + 1):
                    left_ctx = (f"L{offset}", padded[i - offset])
                    right_ctx = (f"R{offset}", padded[i + offset])
                    cooc[w_idx][left_ctx] += 1
                    cooc[w_idx][right_ctx] += 1
                    ctx_freq[left_ctx] += 1
                    ctx_freq[right_ctx] += 1

        # Keep top most informative/frequent context features
        top_contexts = [c for c, _ in ctx_freq.most_common(self.max_contexts)]
        ctx_to_idx = {c: j for j, c in enumerate(top_contexts)}

        if not top_contexts:
            return vocab, None

        # 2. Compute Context Distribution Smoothing (CDS) denominator
        smoothed_ctx = {
            c_idx: (ctx_freq[c] ** self.cds_alpha)
            for c, c_idx in ctx_to_idx.items()
        }
        total_smoothed_ctx = sum(smoothed_ctx.values())

        row_word_totals = {
            w_idx: sum(cnt for c, cnt in ctx_counter.items() if c in ctx_to_idx)
            for w_idx, ctx_counter in cooc.items()
        }
        grand_total = sum(row_word_totals.values())

        if grand_total == 0:
            return vocab, None

        # 3. Populate sparse PPMI entries
        rows, cols, vals = [], [], []
        for w_idx, ctx_counter in cooc.items():
            w_total = row_word_totals[w_idx]
            if w_total == 0:
                continue
            p_w = w_total / grand_total

            for ctx, count_wc in ctx_counter.items():
                c_idx = ctx_to_idx.get(ctx)
                if c_idx is None or count_wc <= 0:
                    continue

                p_wc = count_wc / grand_total
                p_c = smoothed_ctx[c_idx] / total_smoothed_ctx
                pmi = math.log2(p_wc / (p_w * p_c))
                if pmi > 0.0:
                    rows.append(w_idx)
                    cols.append(c_idx)
                    vals.append(pmi)

        ppmi_mat = csr_matrix(
            (vals, (rows, cols)), shape=(len(vocab), len(top_contexts)), dtype=np.float64
        )
        return vocab, ppmi_mat

    def _build_suffix_matrix(self, vocab):
        """Builds a sparse character suffix matrix (lengths 2, 3, 4) for morphological cues."""
        suffix_counts = Counter()
        word_suffixes = []

        for w in vocab:
            suffs = []
            for length in (2, 3, 4):
                if len(w) > length + 1:
                    s = f"SUF_{length}:{w[-length:]}"
                    suffs.append(s)
                    suffix_counts[s] += 1
            word_suffixes.append(suffs)

        valid_suffixes = sorted([s for s, c in suffix_counts.items() if c >= 2])
        if not valid_suffixes:
            return None

        suf_to_idx = {s: j for j, s in enumerate(valid_suffixes)}
        rows, cols, vals = [], [], []
        for w_idx, suffs in enumerate(word_suffixes):
            for s in suffs:
                j = suf_to_idx.get(s)
                if j is not None:
                    rows.append(w_idx)
                    cols.append(j)
                    vals.append(1.0)

        suf_mat = csr_matrix(
            (vals, (rows, cols)),
            shape=(len(vocab), len(valid_suffixes)),
            dtype=np.float64,
        )
        return normalize(suf_mat, norm="l2", axis=1)

    def fit(self, corpus):
        """Builds PPMI (+ optional SVD & suffixes) representations and fits Ward clustering."""
        self.word_to_cluster.clear()
        sequences = self._prepare_sequences(corpus)
        vocab, ppmi_mat = self._build_ppmi_matrix(sequences)

        if ppmi_mat is None or len(vocab) < 2:
            self.word_to_cluster = {w: 0 for w in vocab}
            return self

        # L2-normalize sparse PPMI rows before SVD
        features = normalize(ppmi_mat, norm="l2", axis=1)

        # Optional Truncated SVD smoothing
        if self.svd_components and self.svd_components > 0:
            max_k = min(features.shape[0] - 1, features.shape[1] - 1)
            n_comp = min(self.svd_components, max_k)
            if n_comp >= 2:
                svd = TruncatedSVD(
                    n_components=n_comp, random_state=self.random_state
                )
                dense_features = svd.fit_transform(features)
                features = normalize(dense_features, norm="l2", axis=1)
            else:
                features = features.toarray()
        else:
            features = features.toarray()

        # Optional morphological suffix features (helps low-count nouns)
        if self.include_suffixes:
            suf_mat = self._build_suffix_matrix(vocab)
            if suf_mat is not None:
                features = np.hstack(
                    [features, suf_mat.toarray() * self.suffix_weight]
                )
                features = normalize(features, norm="l2", axis=1)

        n_clusters = min(self.num_clusters, len(vocab))
        ward = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = ward.fit_predict(features)

        self.word_to_cluster = {
            w: int(cid) for w, cid in zip(vocab, labels)
        }
        return self

    def predict(self, words):
        """Returns integer cluster IDs (-1 for out-of-vocabulary words)."""
        return [self.word_to_cluster.get(w.lower(), -1) for w in words]
