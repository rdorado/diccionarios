from collections import Counter
import math
import random
import re

from strategies.base import AcquisitionStrategy



class BayesianHMMNounStrategy(AcquisitionStrategy):
    def __init__(
        self,
        num_states=12,
        alpha=0.1,
        beta=0.01,
        iterations=50,
        min_freq=2,
        seed=42,
    ):
        """
        Args:
            num_states: Number of latent syntactic categories (K).
            alpha: Dirichlet prior on state transitions (smaller = sparser transitions).
            beta: Dirichlet prior on word emissions (smaller = fewer tags per word).
            iterations: Number of full Gibbs sampling sweeps over the corpus.
            min_freq: Words below this count are mapped to <UNK>.
            seed: Random seed for reproducibility.
        """
        self.num_states = num_states
        self.alpha = alpha
        self.beta = beta
        self.iterations = iterations
        self.min_freq = min_freq
        self.rng = random.Random(seed)

        # Learned model parameters
        self.vocab = {}
        self.id_to_word = []
        self.noun_states = set()
        self.trans_probs = []
        self.emit_probs = []
        self.bos_probs = []

    def _prepare_sequences(self, corpus):
        """Normalizes raw string or list of word lists into integer token IDs."""
        if isinstance(corpus, str):
            raw_sents = [
                re.findall(r"\b[a-z]+\b", s.lower())
                for s in re.split(r"[.!?]+", corpus)
            ]
        else:
            raw_sents = [
                [w.lower() for w in sent if w.isalpha()] for sent in corpus
            ]

        raw_sents = [s for s in raw_sents if len(s) >= 2]

        counts = Counter(w for s in raw_sents for w in s)
        valid_words = sorted([w for w, c in counts.items() if c >= self.min_freq])

        self.id_to_word = ["<UNK>"] + valid_words
        self.vocab = {w: idx for idx, w in enumerate(self.id_to_word)}

        encoded = [
            [self.vocab.get(w, 0) for w in sent] for sent in raw_sents
        ]
        return encoded

    def _sample_categorical(self, weights):
        """Samples an index proportional to unnormalized positive weights."""
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for idx, w in enumerate(weights):
            acc += w
            if r <= acc:
                return idx
        return len(weights) - 1

    def fit(self, corpus):
        """Runs Collapsed Gibbs Sampling to infer latent POS states and noun clusters."""
        sequences = self._prepare_sequences(corpus)
        K = self.num_states
        V = len(self.id_to_word)
        BOS = K  # Special index for Beginning-Of-Sentence transitions

        # Sufficient statistics tables
        # trans_counts[prev_state][curr_state]
        trans_counts = [[0] * K for _ in range(K + 1)]
        trans_totals = [0] * (K + 1)

        # emit_counts[state][word_id]
        emit_counts = [[0] * V for _ in range(K)]
        emit_totals = [0] * K

        # Random initialization of latent states for every token
        state_seqs = []
        for sent in sequences:
            states = [self.rng.randrange(K) for _ in sent]
            state_seqs.append(states)
            for i, (w_id, z) in enumerate(zip(sent, states)):
                prev_z = BOS if i == 0 else states[i - 1]
                trans_counts[prev_z][z] += 1
                trans_totals[prev_z] += 1
                emit_counts[z][w_id] += 1
                emit_totals[z] += 1

        # Collapsed Gibbs Sampling sweeps
        for _ in range(self.iterations):
            for sent, states in zip(sequences, state_seqs):
                seq_len = len(sent)
                for i in range(seq_len):
                    w_id = sent[i]
                    old_z = states[i]
                    prev_z = BOS if i == 0 else states[i - 1]
                    next_z = states[i + 1] if i + 1 < seq_len else None

                    # 1. Decrement counts for current token
                    trans_counts[prev_z][old_z] -= 1
                    trans_totals[prev_z] -= 1
                    emit_counts[old_z][w_id] -= 1
                    emit_totals[old_z] -= 1
                    if next_z is not None:
                        trans_counts[old_z][next_z] -= 1
                        trans_totals[old_z] -= 1

                    # 2. Compute unnormalized posterior for each candidate state z
                    weights = [0.0] * K
                    for z in range(K):
                        # P(z | prev_z)
                        p_prev = (trans_counts[prev_z][z] + self.alpha) / (
                            trans_totals[prev_z] + K * self.alpha
                        )
                        # P(w | z)
                        p_emit = (emit_counts[z][w_id] + self.beta) / (
                            emit_totals[z] + V * self.beta
                        )
                        # P(next_z | z)
                        if next_z is not None:
                            # Handle self-transition edge case when prev_z == z == next_z
                            extra_num = 1 if (prev_z == z and next_z == z) else 0
                            extra_den = 1 if prev_z == z else 0
                            p_next = (
                                trans_counts[z][next_z] + extra_num + self.alpha
                            ) / (trans_totals[z] + extra_den + K * self.alpha)
                        else:
                            p_next = 1.0

                        weights[z] = p_prev * p_emit * p_next

                    # 3. Sample new state and increment counts
                    new_z = self._sample_categorical(weights)
                    states[i] = new_z

                    trans_counts[prev_z][new_z] += 1
                    trans_totals[prev_z] += 1
                    emit_counts[new_z][w_id] += 1
                    emit_totals[new_z] += 1
                    if next_z is not None:
                        trans_counts[new_z][next_z] += 1
                        trans_totals[new_z] += 1

        # Compute MAP parameter estimates from final counts for Viterbi decoding
        self.bos_probs = [
            (trans_counts[BOS][z] + self.alpha) / (trans_totals[BOS] + K * self.alpha)
            for z in range(K)
        ]
        self.trans_probs = [
            [
                (trans_counts[z1][z2] + self.alpha)
                / (trans_totals[z1] + K * self.alpha)
                for z2 in range(K)
            ]
            for z1 in range(K)
        ]
        self.emit_probs = [
            [
                (emit_counts[z][w] + self.beta) / (emit_totals[z] + V * self.beta)
                for w in range(V)
            ]
            for z in range(K)
        ]

        # Automatically identify which latent states represent NOUNs
        self._identify_noun_states(emit_counts, emit_totals, trans_counts, trans_totals)
        return self

    def _identify_noun_states(
        self, emit_counts, emit_totals, trans_counts, trans_totals
    ):
        """
        Unsupervised cluster labeling:
        1. Find the closed-class 'determiner-like' state (low entropy, high token frequency).
        2. Select open-class states (high emission entropy) most strongly preceded by it.
        """
        K = self.num_states
        entropies = []
        for z in range(K):
            total = emit_totals[z]
            if total == 0:
                entropies.append(0.0)
                continue
            ent = -sum(
                (c / total) * math.log(c / total)
                for c in emit_counts[z]
                if c > 0
            )
            entropies.append(ent)

        # Determiners/articles form a tight closed class with high frequency & low entropy
        det_state = max(
            range(K),
            key=lambda z: emit_totals[z] / (entropies[z] + 0.5),
        )

        # Score candidate noun states by P(z | det_state) * emission_entropy(z)
        noun_scores = {}
        det_total = trans_totals[det_state] + K * self.alpha
        for z in range(K):
            if z == det_state or emit_totals[z] == 0:
                noun_scores[z] = -1.0
                continue
            p_after_det = (trans_counts[det_state][z] + self.alpha) / det_total
            noun_scores[z] = p_after_det * entropies[z]

        # Pick top states accounting for noun behavior (typically top 2 open-class states)
        ranked_states = sorted(noun_scores, key=noun_scores.get, reverse=True)
        top_n = max(1, K // 6)
        self.noun_states = {
            z for z in ranked_states[:top_n] if noun_scores[z] > 0
        }

    def _viterbi_decode(self, word_ids):
        """Finds the most probable sequence of latent states using Viterbi."""
        K = self.num_states
        T = len(word_ids)
        if T == 0:
            return []

        dp = [[-1e18] * K for _ in range(T)]
        backptr = [[0] * K for _ in range(T)]

        w0 = word_ids[0]
        for z in range(K):
            dp[0][z] = math.log(self.bos_probs[z]) + math.log(self.emit_probs[z][w0])

        for t in range(1, T):
            wt = word_ids[t]
            for curr_z in range(K):
                emit_log = math.log(self.emit_probs[curr_z][wt])
                best_score = -1e18
                best_prev = 0
                for prev_z in range(K):
                    score = (
                        dp[t - 1][prev_z]
                        + math.log(self.trans_probs[prev_z][curr_z])
                        + emit_log
                    )
                    if score > best_score:
                        best_score = score
                        best_prev = prev_z
                dp[t][curr_z] = best_score
                backptr[t][curr_z] = best_prev

        # Backtrack
        states = [0] * T
        states[T - 1] = max(range(K), key=lambda z: dp[T - 1][z])
        for t in range(T - 2, -1, -1):
            states[t] = backptr[t + 1][states[t + 1]]

        return states

    def predict(self, words):
        """Decodes words in sequence context and returns 'NOUN' or 'OTHER'."""
        if not words:
            return []
        word_ids = [self.vocab.get(w.lower(), 0) for w in words]
        inferred_states = self._viterbi_decode(word_ids)
        return [
            "NOUN" if z in self.noun_states else "OTHER"
            for z in inferred_states
        ]


# --- Example Usage ---
if __name__ == "__main__":
    corpus_sequences = [
        ["the", "dog", "chased", "the", "cat", "across", "the", "yard"],
        ["a", "small", "bird", "sat", "on", "the", "fence"],
        ["the", "woman", "opened", "the", "door", "and", "looked", "at", "the", "street"],
        ["a", "man", "walked", "his", "dog", "near", "the", "park"],
        ["the", "car", "stopped", "at", "the", "corner", "of", "the", "road"],
        ["the", "cat", "jumped", "onto", "the", "table", "in", "the", "kitchen"],
        ["the", "book", "lay", "on", "the", "floor", "beside", "the", "chair"],
        ["a", "bird", "flew", "over", "the", "house", "and", "landed", "in", "the", "tree"],
    ] * 10  # Repeated so Gibbs sampler has enough counts to converge

    strategy = BayesianHMMNounStrategy(
        num_states=8,
        alpha=0.1,
        beta=0.01,
        iterations=60,
        min_freq=2,
        seed=42,
    )
    strategy.fit(corpus_sequences)

    test_sentence = ["the", "dog", "sat", "on", "the", "table"]
    predictions = strategy.predict(test_sentence)

    for word, label in zip(test_sentence, predictions):
        print(f"{word:<10} -> {label}")
