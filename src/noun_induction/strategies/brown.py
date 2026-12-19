
from collections import Counter, defaultdict
import math
import re

from strategies.base import AcquisitionStrategy


class BrownClusteringNounStrategy(AcquisitionStrategy):
    def __init__(
        self,
        num_clusters=12,
        min_freq=2,
        max_vocab=2000,
    ):
        """
        Args:
            num_clusters: Target number of word clusters (C).
            min_freq: Minimum token frequency to include a word in clustering.
            max_vocab: Cap on active vocabulary size to keep pure-Python merges fast.
        """
        self.num_clusters = num_clusters
        self.min_freq = min_freq
        self.max_vocab = max_vocab

        self.word_to_cluster = {}
        self.noun_clusters = set()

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
        return [["<BOS>"] + s + ["<EOS>"] for s in raw_sents if len(s) >= 2]

    def _mutual_info_weight(self, count_ab, count_a, count_b, total_bigrams):
        """Computes p(a, b) * log(p(a, b) / (p(a) * p(b)))."""
        if count_ab == 0 or count_a == 0 or count_b == 0:
            return 0.0
        p_ab = count_ab / total_bigrams
        p_a = count_a / total_bigrams
        p_b = count_b / total_bigrams
        return p_ab * math.log(p_ab / (p_a * p_b))

    def fit(self, corpus):
        """Runs Windowed Brown Clustering and identifies noun clusters."""
        sequences = self._prepare_sequences(corpus)

        # 1. Count unigrams and bigrams
        unigrams = Counter()
        bigrams = Counter()
        for sent in sequences:
            for i in range(len(sent)):
                unigrams[sent[i]] += 1
                if i + 1 < len(sent):
                    bigrams[(sent[i], sent[i + 1])] += 1

        # Sort vocabulary by frequency descending (excluding boundary markers from merging)
        special = {"<BOS>", "<EOS>"}
        vocab = [
            w
            for w, c in unigrams.most_common()
            if w not in special and c >= self.min_freq
        ][: self.max_vocab]

        total_bigrams = sum(bigrams.values())
        if total_bigrams == 0 or len(vocab) <= self.num_clusters:
            self.word_to_cluster = {w: i for i, w in enumerate(vocab)}
            self.noun_clusters = set(self.word_to_cluster.values())
            return self

        # 2. Initialize active clusters with top C most frequent words + boundary markers
        active_clusters = {}
        next_cid = 0
        for token in ["<BOS>", "<EOS>"] + vocab[: self.num_clusters]:
            active_clusters[next_cid] = [token]
            next_cid += 1

        # Track cluster-level unigram and bigram counts
        c_left = Counter()   # Count of bigrams starting with cluster c
        c_right = Counter()  # Count of bigrams ending with cluster c
        c_bi = defaultdict(Counter)  # c_bi[c1][c2] = count

        word_to_cid = {
            words[0]: cid for cid, words in active_clusters.items()
        }

        for (w1, w2), cnt in bigrams.items():
            if w1 in word_to_cid and w2 in word_to_cid:
                c1, c2 = word_to_cid[w1], word_to_cid[w2]
                c_bi[c1][c2] += cnt
                c_left[c1] += cnt
                c_right[c2] += cnt

        def pair_mi(c1, c2):
            return self._mutual_info_weight(
                c_bi[c1][c2], c_left[c1], c_right[c2], total_bigrams
            )

        def merge_loss(c1, c2):
            """Calculates exact AMI loss if clusters c1 and c2 are merged."""
            # Current MI contribution involving c1 or c2
            neighbors = (
                set(c_bi[c1].keys())
                | set(c_bi[c2].keys())
                | {k for k in active_clusters if c1 in c_bi[k] or c2 in c_bi[k]}
            )
            before = 0.0
            for k in neighbors:
                if k != c1 and k != c2:
                    before += pair_mi(c1, k) + pair_mi(k, c1)
                    before += pair_mi(c2, k) + pair_mi(k, c2)
            before += pair_mi(c1, c1) + pair_mi(c2, c2) + pair_mi(c1, c2) + pair_mi(c2, c1)

            # Merged MI contribution
            m_left = c_left[c1] + c_left[c2]
            m_right = c_right[c1] + c_right[c2]
            after = 0.0
            for k in neighbors:
                if k != c1 and k != c2:
                    after += self._mutual_info_weight(
                        c_bi[c1][k] + c_bi[c2][k], m_left, c_right[k], total_bigrams
                    )
                    after += self._mutual_info_weight(
                        c_bi[k][c1] + c_bi[k][c2], c_left[k], m_right, total_bigrams
                    )
            self_bi = c_bi[c1][c1] + c_bi[c1][c2] + c_bi[c2][c1] + c_bi[c2][c2]
            after += self._mutual_info_weight(self_bi, m_left, m_right, total_bigrams)

            return before - after

        def execute_merge(c1, c2):
            """Merges c2 into c1 in-place."""
            active_clusters[c1].extend(active_clusters[c2])
            for w in active_clusters[c2]:
                word_to_cid[w] = c1
            del active_clusters[c2]

            c_left[c1] += c_left[c2]
            c_right[c1] += c_right[c2]
            del c_left[c2]
            del c_right[c2]

            # Update outgoing bigrams
            for k, cnt in list(c_bi[c2].items()):
                target = c1 if k == c2 else k
                c_bi[c1][target] += cnt
            del c_bi[c2]

            # Update incoming bigrams
            for k in list(c_bi.keys()):
                if c2 in c_bi[k]:
                    c_bi[k][c1] += c_bi[k][c2]
                    del c_bi[k][c2]

        # 3. Windowed agglomerative loop: add next word -> merge best pair
        protected = {word_to_cid["<BOS>"], word_to_cid["<EOS>"]}
        for new_word in vocab[self.num_clusters :]:
            cid = next_cid
            next_cid += 1
            active_clusters[cid] = [new_word]
            word_to_cid[new_word] = cid

            # Add bigrams connecting new_word to currently active words
            for (w1, w2), cnt in bigrams.items():
                if (w1 == new_word and w2 in word_to_cid) or (
                    w2 == new_word and w1 in word_to_cid
                ):
                    c1, c2 = word_to_cid[w1], word_to_cid[w2]
                    c_bi[c1][c2] += cnt
                    c_left[c1] += cnt
                    c_right[c2] += cnt

            # Find mergeable pair with minimum AMI loss
            mergeable = [c for c in active_clusters if c not in protected]
            best_pair = None
            min_loss = float("inf")
            for i in range(len(mergeable)):
                for j in range(i + 1, len(mergeable)):
                    loss = merge_loss(mergeable[i], mergeable[j])
                    if loss < min_loss:
                        min_loss = loss
                        best_pair = (mergeable[i], mergeable[j])

            if best_pair:
                execute_merge(*best_pair)

        # Clean out boundary clusters
        for p in protected:
            for w in active_clusters[p]:
                word_to_cid.pop(w, None)
            del active_clusters[p]

        self.word_to_cluster = word_to_cid
        self._identify_noun_clusters(active_clusters, unigrams, c_bi, c_left)
        return self

    def _identify_noun_clusters(self, active_clusters, unigrams, c_bi, c_left):
        """
        Identifies noun clusters automatically:
        1. Finds the tightest high-frequency function-word cluster (determiners).
        2. Scores open-class clusters (high type diversity) following it.
        """
        cids = list(active_clusters.keys())
        if not cids:
            self.noun_clusters = set()
            return

        # Determiner cluster has high token count concentrated in very few word types
        det_cid = max(
            cids,
            key=lambda c: sum(unigrams[w] for w in active_clusters[c])
            / (len(active_clusters[c]) + 0.5),
        )

        scores = {}
        det_out = max(1, c_left[det_cid])
        for c in cids:
            if c == det_cid:
                scores[c] = -1.0
                continue
            p_after_det = c_bi[det_cid][c] / det_out
            type_diversity = math.log(len(active_clusters[c]) + 1)
            scores[c] = p_after_det * type_diversity

        ranked = sorted(scores, key=scores.get, reverse=True)
        top_n = max(1, len(cids) // 4)
        self.noun_clusters = {c for c in ranked[:top_n] if scores[c] > 0}

    def predict(self, words):
        """Returns 'NOUN' if the word's learned Brown cluster is a noun cluster."""
        preds = []
        for w in words:
            cid = self.word_to_cluster.get(w.lower())
            preds.append("NOUN" if cid in self.noun_clusters else "OTHER")
        return preds
