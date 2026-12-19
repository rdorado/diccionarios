from collections import Counter, defaultdict
import math
import re

from strategies.base import AcquisitionStrategy

class FrequentFrameNounStrategy(AcquisitionStrategy):
    def __init__(
        self,
        seed_nouns,
        min_freq=3,
        top_frames=50,
        iterations=3,
        top_k_per_iter=15,
    ):
        self.seed_nouns = [w.lower() for w in seed_nouns]
        self.min_freq = min_freq
        self.top_frames = top_frames
        self.iterations = iterations
        self.top_k_per_iter = top_k_per_iter

        # Internal state populated during fit()
        self.vocab = Counter()
        self.left_ctx = defaultdict(Counter)
        self.right_ctx = defaultdict(Counter)
        self.frame_to_words = defaultdict(Counter)
        self.valid_words = set()
        self.learned_nouns = set()

    def _prepare_sequences(self, corpus):
        """Accepts either a raw string or an iterable of tokenized sentences."""
        if isinstance(corpus, str):
            sentences = re.split(r'[.!?]+', corpus.lower())
            tokenized = []
            for s in sentences:
                tokens = re.findall(r'\b[a-z]+\b', s)
                if len(tokens) >= 3:
                    tokenized.append(['<BOS>'] + tokens + ['<EOS>'])
            return tokenized

        # Assumes iterable of token lists, e.g., [['the', 'dog', 'runs'], ...]
        tokenized = []
        for sent in corpus:
            tokens = [t.lower() for t in sent if t.isalpha()]
            if len(tokens) >= 3:
                tokenized.append(['<BOS>'] + tokens + ['<EOS>'])
        return tokenized

    def _cosine_similarity(self, word_a, word_b):
        """Computes distributional similarity using left and right bigram vectors."""
        vec_a = {f'L:{k}': v for k, v in self.left_ctx[word_a].items()}
        vec_a.update({f'R:{k}': v for k, v in self.right_ctx[word_a].items()})

        vec_b = {f'L:{k}': v for k, v in self.left_ctx[word_b].items()}
        vec_b.update({f'R:{k}': v for k, v in self.right_ctx[word_b].items()})

        common = set(vec_a.keys()) & set(vec_b.keys())
        if not common:
            return 0.0

        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b)

    def _bootstrap_nouns(self):
        """Runs iterative frame + distributional bootstrapping to populate self.learned_nouns."""
        known_nouns = {w for w in self.seed_nouns if w in self.valid_words}
        if not known_nouns:
            raise ValueError("None of the seed nouns met min_freq in the corpus.")

        for _ in range(self.iterations):
            frame_scores = {}
            for frame, word_counts in self.frame_to_words.items():
                total_in_frame = sum(word_counts.values())
                if total_in_frame < 2:
                    continue
                noun_hits = sum(
                    count for w, count in word_counts.items() if w in known_nouns
                )
                if noun_hits > 0:
                    precision = noun_hits / total_in_frame
                    frame_scores[frame] = precision * math.log(total_in_frame + 1)

            best_frames = sorted(
                frame_scores, key=frame_scores.get, reverse=True
            )[:self.top_frames]

            candidates = Counter()
            for frame in best_frames:
                for w, count in self.frame_to_words[frame].items():
                    if w in self.valid_words and w not in known_nouns:
                        candidates[w] += count * frame_scores[frame]

            final_scores = {}
            for cand, frame_score in candidates.items():
                avg_sim = sum(
                    self._cosine_similarity(cand, seed) for seed in known_nouns
                ) / len(known_nouns)
                final_scores[cand] = frame_score * (0.5 + avg_sim)

            new_nouns = sorted(
                final_scores, key=final_scores.get, reverse=True
            )[:self.top_k_per_iter]

            if not new_nouns:
                break

            known_nouns.update(new_nouns)

        self.learned_nouns = known_nouns

    def fit(self, corpus):
        """Learns distributional contexts from unannotated sequences and induces noun lexicon."""
        # Reset state in case fit() is called multiple times
        self.vocab.clear()
        self.left_ctx.clear()
        self.right_ctx.clear()
        self.frame_to_words.clear()

        sequences = self._prepare_sequences(corpus)
        for sent in sequences:
            for i in range(1, len(sent) - 1):
                w = sent[i]
                prev_w = sent[i - 1]
                next_w = sent[i + 1]

                self.vocab[w] += 1
                self.left_ctx[w][prev_w] += 1
                self.right_ctx[w][next_w] += 1
                self.frame_to_words[(prev_w, next_w)][w] += 1

        self.valid_words = {
            w for w, c in self.vocab.items() if c >= self.min_freq
        }
        self._bootstrap_nouns()
        return self

    def predict(self, words):
        """Returns 'NOUN' or 'OTHER' for each word in the input sequence."""
        return [
            "NOUN" if word.lower() in self.learned_nouns else "OTHER"
            for word in words
        ]


# --- Example Usage ---
if __name__ == "__main__":
    # Works with either raw text or pre-tokenized lists of word sequences
    corpus_sequences = [
        ["the", "dog", "chased", "the", "cat", "across", "the", "yard"],
        ["a", "small", "bird", "sat", "on", "the", "fence"],
        ["the", "woman", "opened", "the", "door", "and", "looked", "at", "the", "street"],
        ["a", "man", "walked", "his", "dog", "near", "the", "park"],
        ["the", "car", "stopped", "at", "the", "corner", "of", "the", "road"],
        ["the", "cat", "jumped", "onto", "the", "table", "in", "the", "kitchen"],
        ["the", "book", "lay", "on", "the", "floor", "beside", "the", "chair"],
        ["a", "bird", "flew", "over", "the", "house", "and", "landed", "in", "the", "tree"],
    ] * 3

    strategy = FrequentFrameNounStrategy(
        seed_nouns=["dog", "car", "book"],
        min_freq=3,
        top_frames=20,
        iterations=3,
        top_k_per_iter=5,
    )
    strategy.fit(corpus_sequences)

    test_words = ["the", "cat", "jumped", "onto", "table", "house", "flew"]
    predictions = strategy.predict(test_words)

    for word, label in zip(test_words, predictions):
        print(f"{word:<10} -> {label}")
