import math
import random
from collections import Counter, defaultdict

def tokenize(text):
    return text.lower().split()

# -----------------------------
# 4. Inspect states (POS-like)
# -----------------------------
def top_words_for_state(hmm, state, id2word, topn=10):
    probs = hmm.B[state]
    idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:topn]
    return [(id2word[i], probs[i]) for i in idx]


#  -----------------------------
# 6. Heuristics
#  -----------------------------

stopwords = {"the", "a", "an", "and", "of", "to", "on", "in", "is", "are"}

def state_entropy(B_row):
    return -sum(p * math.log(p + 1e-12) for p in B_row)

def stopword_mass(B_row, id2word):
    return sum(B_row[i] for i, w in id2word.items() if w in stopwords)

def avg_word_length(B_row, id2word):
    return sum(len(id2word[i]) * B_row[i] for i in range(len(B_row)))

def noun_score(B_row, id2word):
    H = state_entropy(B_row)
    SW = stopword_mass(B_row, id2word)
    L = avg_word_length(B_row, id2word)

    # Normalize heuristics into a single score
    return H + 2.0 * L - 5.0 * SW


def pick_noun_state(hmm, id2word):
    scores = []
    for s in range(hmm.n_states):
        score = noun_score(hmm.B[s], id2word)
        scores.append((score, s))
    scores.sort(reverse=True)
    return scores[0][1]   # best state


# -----------------------------
# 2. Simple Multinomial HMM
# -----------------------------
class HMM:
    def __init__(self, n_states, n_obs, seed=0):
        random.seed(seed)
        self.n_states = n_states
        self.n_obs = n_obs

        # Initial state distribution pi
        self.pi = [1.0 / n_states] * n_states

        # Transition matrix A (states x states)
        self.A = [[1.0 / n_states for _ in range(n_states)]
                  for _ in range(n_states)]

        # Emission matrix B (states x observations)
        self.B = [[1.0 / n_obs for _ in range(n_obs)]
                  for _ in range(n_states)]

    def print_params(self):
        print("Initial state distribution (pi):")
        for i in range(self.n_states):
            print(f"  State {i}: {self.pi[i]:.3f}")

        print("\nTransition matrix (A):")
        for i in range(self.n_states):
            print(f"  From state {i}: " + " ".join(f"{self.A[i][j]:.3f}" for j in range(self.n_states)))

        print("\nEmission matrix (B):")
        for i in range(self.n_states):
            top_obs = sorted(range(self.n_obs), key=lambda j: self.B[i][j], reverse=True)[:5]
            print(f"  State {i}: " + " ".join(f"{id2word[j]}({self.B[i][j]:.3f})" for j in top_obs))

    def _normalize(self, vec):
        s = sum(vec)
        if s == 0:
            return [1.0 / len(vec)] * len(vec)
        return [v / s for v in vec]

    def _forward(self, obs_seq):
        T = len(obs_seq)
        alpha = [[0.0] * self.n_states for _ in range(T)]
        scale = [0.0] * T  # scaling to avoid underflow

        # init
        for i in range(self.n_states):
            alpha[0][i] = self.pi[i] * self.B[i][obs_seq[0]]
        scale[0] = sum(alpha[0])
        if scale[0] == 0:
            scale[0] = 1e-12
        for i in range(self.n_states):
            alpha[0][i] /= scale[0]

        # recursion
        for t in range(1, T):
            for j in range(self.n_states):
                s = 0.0
                for i in range(self.n_states):
                    s += alpha[t-1][i] * self.A[i][j]
                alpha[t][j] = s * self.B[j][obs_seq[t]]
            scale[t] = sum(alpha[t])
            if scale[t] == 0:
                scale[t] = 1e-12
            for j in range(self.n_states):
                alpha[t][j] /= scale[t]

        log_likelihood = sum(math.log(c) for c in scale)
        return alpha, scale, log_likelihood

    def _backward(self, obs_seq, scale):
        T = len(obs_seq)
        beta = [[0.0] * self.n_states for _ in range(T)]

        # init
        for i in range(self.n_states):
            beta[T-1][i] = 1.0 / scale[T-1]

        # recursion
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                s = 0.0
                for j in range(self.n_states):
                    s += self.A[i][j] * self.B[j][obs_seq[t+1]] * beta[t+1][j]
                beta[t][i] = s / scale[t]

        return beta

    def baum_welch(self, sequences, n_iter=20):
        for iteration in range(n_iter):
            # Expected counts
            pi_exp = [0.0] * self.n_states
            A_exp = [[0.0] * self.n_states for _ in range(self.n_states)]
            B_exp = [[0.0] * self.n_obs for _ in range(self.n_states)]
            total_loglik = 0.0

            for obs_seq in sequences:
                alpha, scale, loglik = self._forward(obs_seq)
                beta = self._backward(obs_seq, scale)
                T = len(obs_seq)
                total_loglik += loglik

                # gamma[t][i] = P(state i at time t | obs)
                gamma = [[0.0] * self.n_states for _ in range(T)]
                # xi[t][i][j] = P(state i at t, state j at t+1 | obs)
                xi = [[[0.0] * self.n_states for _ in range(self.n_states)]
                      for _ in range(T-1)]

                for t in range(T):
                    denom = 0.0
                    for i in range(self.n_states):
                        gamma[t][i] = alpha[t][i] * beta[t][i]
                        denom += gamma[t][i]
                    if denom == 0:
                        denom = 1e-12
                    for i in range(self.n_states):
                        gamma[t][i] /= denom

                for t in range(T-1):
                    denom = 0.0
                    for i in range(self.n_states):
                        for j in range(self.n_states):
                            xi[t][i][j] = (alpha[t][i] *
                                           self.A[i][j] *
                                           self.B[j][obs_seq[t+1]] *
                                           beta[t+1][j])
                            denom += xi[t][i][j]
                    if denom == 0:
                        denom = 1e-12
                    for i in range(self.n_states):
                        for j in range(self.n_states):
                            xi[t][i][j] /= denom

                # accumulate expectations
                for i in range(self.n_states):
                    pi_exp[i] += gamma[0][i]

                for t in range(T-1):
                    for i in range(self.n_states):
                        for j in range(self.n_states):
                            A_exp[i][j] += xi[t][i][j]

                for t in range(T):
                    for i in range(self.n_states):
                        B_exp[i][obs_seq[t]] += gamma[t][i]

            # M-step: re-estimate parameters
            self.pi = self._normalize(pi_exp)

            for i in range(self.n_states):
                self.A[i] = self._normalize(A_exp[i])

            for i in range(self.n_states):
                self.B[i] = self._normalize(B_exp[i])

            print(f"Iteration {iteration+1}, log-likelihood = {total_loglik:.3f}")

    def viterbi(self, obs_seq):
        T = len(obs_seq)
        delta = [[0.0] * self.n_states for _ in range(T)]
        psi = [[0] * self.n_states for _ in range(T)]

        # init
        for i in range(self.n_states):
            delta[0][i] = math.log(self.pi[i] + 1e-12) + math.log(self.B[i][obs_seq[0]] + 1e-12)
            psi[0][i] = 0

        # recursion
        for t in range(1, T):
            for j in range(self.n_states):
                best_val = -1e18
                best_state = 0
                for i in range(self.n_states):
                    val = delta[t-1][i] + math.log(self.A[i][j] + 1e-12)
                    if val > best_val:
                        best_val = val
                        best_state = i
                delta[t][j] = best_val + math.log(self.B[j][obs_seq[t]] + 1e-12)
                psi[t][j] = best_state

        # backtrack
        states = [0] * T
        last_state = max(range(self.n_states), key=lambda i: delta[T-1][i])
        states[T-1] = last_state
        for t in range(T-2, -1, -1):
            states[t] = psi[t+1][states[t+1]]

        return states


# -----------------------------
# 1. Toy corpus & preprocessing
# -----------------------------
raw_docs = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "a cat chased the mouse",
    "the mouse ate the cheese",
    "dogs and cats like food",
]

sentences = [tokenize(d) for d in raw_docs]

# Build vocabulary
word_counts = Counter(w for sent in sentences for w in sent)
vocab = sorted(word_counts.keys())
word2id = {w: i for i, w in enumerate(vocab)}
id2word = {i: w for w, i in word2id.items()}

# Convert sentences to sequences of word IDs
sequences = [[word2id[w] for w in sent] for sent in sentences]

# -----------------------------
# 3. Train HMM
# -----------------------------
n_states = 4  # you can tune this
n_obs = len(vocab)

hmm = HMM(n_states=n_states, n_obs=n_obs, seed=42)
hmm.baum_welch(sequences, n_iter=20)

print("\nTop words per state:")
for s in range(n_states):
    print(f"\nState {s}:")
    for w, p in top_words_for_state(hmm, s, id2word, topn=10):
        print(f"  {w:10s} {p:.3f}")

# -----------------------------
# 5. Decode a sentence
# -----------------------------
test_sent = "the cat ate the cheese"
test_ids = [word2id[w] for w in tokenize(test_sent)]
states = hmm.viterbi(test_ids)

print("\n--> States:")
print(states)

print("\nDecoded states for:", test_sent)
for w, st in zip(tokenize(test_sent), states):
    print(f"  {w:10s} -> state {st}")

noun_state = pick_noun_state(hmm, id2word)
print("Detected noun state:", noun_state)

hmm.print_params()