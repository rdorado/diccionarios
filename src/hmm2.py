import math
from collections import defaultdict
import random

from preprocess import read_preprocessed

def normalize(d):
    s = sum(d.values())
    if s == 0:
        return {k: 1/len(d) for k in d}
    return {k: v/s for k, v in d.items()}

class HMM:
    def __init__(self, states, vocab):
        self.states = states
        self.vocab = vocab

        # Initialize parameters uniformly

        self.pi = normalize({s: random.random() for s in states})
        self.A = {s: normalize({s2: random.random() for s2 in states}) for s in states}
        self.B = {s: normalize({w: random.random() for w in vocab}) for s in states}
        #self.pi = normalize({s: 1 for s in states})
        #self.A = {s: normalize({s2: 1 for s2 in states}) for s in states}
        #self.B = {s: normalize({w: 1 for w in vocab}) for s in states}

    # Forward probabilities α_t(s)
    def forward(self, seq):
        alpha = []
        alpha_t = {}
        for s in self.states:
            alpha_t[s] = self.pi[s] * self.B[s][seq[0]]
        alpha.append(alpha_t)

        for t in range(1, len(seq)):
            alpha_t = {}
            for s in self.states:
                alpha_t[s] = sum(alpha[t-1][sp] * self.A[sp][s] for sp in self.states) * self.B[s][seq[t]]
            alpha.append(alpha_t)

        return alpha

    # Backward probabilities β_t(s)
    def backward(self, seq):
        beta = []
        beta_t = {s: 1 for s in self.states}
        beta.append(beta_t)

        for t in range(len(seq)-2, -1, -1):
            beta_t = {}
            for s in self.states:
                beta_t[s] = sum(
                    self.A[s][sp] *
                    self.B[sp][seq[t+1]] *
                    beta[0][sp]
                for sp in self.states)
            beta.insert(0, beta_t)

        return beta

    # Baum–Welch training
    def train(self, documents, iterations=10):
        for it in range(iterations):
            # Expected counts
            exp_pi = {s: 0 for s in self.states}
            exp_A = {s: {s2: 0 for s2 in self.states} for s in self.states}
            exp_B = {s: {w: 0 for w in self.vocab} for s in self.states}

            for seq in documents:
                alpha = self.forward(seq)
                beta = self.backward(seq)

                # Sequence probability
                prob_seq = sum(alpha[-1][s] for s in self.states)

                # γ_t(s): posterior state probability
                gamma = []
                for t in range(len(seq)):
                    g = {}
                    for s in self.states:
                        g[s] = (alpha[t][s] * beta[t][s]) / prob_seq
                    gamma.append(g)

                # ξ_t(s, s'): posterior transition probability
                xi = []
                for t in range(len(seq)-1):
                    xi_t = {}
                    denom = 0
                    for s in self.states:
                        for s2 in self.states:
                            denom += alpha[t][s] * self.A[s][s2] * self.B[s2][seq[t+1]] * beta[t+1][s2]

                    for s in self.states:
                        for s2 in self.states:
                            xi_t[(s, s2)] = (alpha[t][s] * self.A[s][s2] *
                                             self.B[s2][seq[t+1]] * beta[t+1][s2]) / denom
                    xi.append(xi_t)

                # Update expected counts
                for s in self.states:
                    exp_pi[s] += gamma[0][s]

                for t in range(len(seq)-1):
                    for s in self.states:
                        for s2 in self.states:
                            exp_A[s][s2] += xi[t][(s, s2)]

                for t, w in enumerate(seq):
                    for s in self.states:
                        exp_B[s][w] += gamma[t][s]

            # Normalize to update parameters
            self.pi = normalize(exp_pi)
            self.A = {s: normalize(exp_A[s]) for s in self.states}
            self.B = {s: normalize(exp_B[s]) for s in self.states}

        return self.pi, self.A, self.B

# Example vocabulary and states
#states = ["NOUN", "VERB", "ADJ", "ADV", "DET", "PRON", "PREP", "CONJ"]
states = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
#vocab = ["dog", "runs", "cat", "eats"]

# Example documents (list of word sequences)
"""
raw_docs = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "a cat chased the mouse",
    "the mouse ate the cheese",
    "dogs and cats like food",
]
"""

documents = read_preprocessed("output/wiki/preprocess_t")

#print(documents)

#documents = [
#    ["dog", "runs"],
#    ["cat", "eats"],
#    ["dog", "eats"],
#]
#documents = [doc.split() for doc in raw_docs]
vocab = set(word for doc in documents for word in doc)
print(vocab)

hmm = HMM(states, vocab)
pi, A, B = hmm.train(documents, iterations=100)

print("\nInitial probabilities:")
for s, prob in pi.items():
    print(f"  {s}: {prob}")

print("\nTransition matrix:")
for s, probs in A.items():
    print(f"  {s}:")
    for s2, prob in probs.items():
        if prob > 0.01:  # Only print transitions with significant probability 
            print(f"    {s2}: {prob}")

print("\nEmission matrix:")
for s, probs in B.items():
    print(f"  {s}:")
    for w, prob in probs.items():
        if prob > 0.01:  # Only print words with significant probability
            print(f"    {w}: {prob}")