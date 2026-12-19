import numpy as np
from collections import Counter

def dirichlet_expectation(alpha):
    # E[log(theta)] for Dirichlet(alpha)
    return np.log(alpha) - np.log(np.sum(alpha))

def variational_inference_doc(word_ids, word_counts, alpha, beta, max_iter=100, tol=1e-4):
    """
    Variational inference for a single document.
    word_ids: indices of words in vocab
    word_counts: counts for each word in this doc
    alpha: (K,)
    beta: (K, V)
    """
    K, V = beta.shape
    # Initialize gamma and phi
    gamma = alpha + np.sum(word_counts) / K
    Elogtheta = dirichlet_expectation(gamma)
    phi = np.ones((len(word_ids), K)) / K

    for _ in range(max_iter):
        gamma_old = gamma.copy()

        # Update phi
        for n, w in enumerate(word_ids):
            log_phi_n = Elogtheta + np.log(beta[:, w])
            log_phi_n -= np.max(log_phi_n)
            phi_n = np.exp(log_phi_n)
            phi_n /= np.sum(phi_n)
            phi[n, :] = phi_n

        # Update gamma
        gamma = alpha + np.dot(word_counts, phi)
        Elogtheta = dirichlet_expectation(gamma)

        # Convergence check
        if np.linalg.norm(gamma - gamma_old) < tol:
            break

    return gamma, phi

def lda_variational_em(corpus, K=2, alpha=0.5, eta=0.5, n_iters=50, max_vi_iter=100):
    """
    corpus: list of documents, each a list of tokens (strings)
    K: number of topics
    alpha: Dirichlet prior for doc-topic
    eta: Dirichlet prior for topic-word
    """
    # Build vocabulary
    all_tokens = [w for doc in corpus for w in doc]
    vocab = list(set(all_tokens))
    V = len(vocab)
    word2id = {w: i for i, w in enumerate(vocab)}

    # Convert corpus to word-id/count representation
    docs_word_ids = []
    docs_word_counts = []
    for doc in corpus:
        counts = Counter([word2id[w] for w in doc])
        ids = np.array(list(counts.keys()), dtype=int)
        cts = np.array(list(counts.values()), dtype=float)
        docs_word_ids.append(ids)
        docs_word_counts.append(cts)

    D = len(corpus)
    alpha_vec = np.ones(K) * alpha

    # Initialize beta randomly
    beta = np.random.gamma(100., 1./100., (K, V))
    beta /= beta.sum(axis=1, keepdims=True)

    for it in range(n_iters):
        # E-step: variational inference for each doc
        gammas = []
        phis = []
        suff_stats = np.zeros((K, V))

        for d in range(D):
            ids = docs_word_ids[d]
            cts = docs_word_counts[d]
            gamma_d, phi_d = variational_inference_doc(ids, cts, alpha_vec, beta, max_iter=max_vi_iter)
            gammas.append(gamma_d)
            phis.append(phi_d)

            # Accumulate expected counts for beta
            for n, w in enumerate(ids):
                suff_stats[:, w] += cts[n] * phi_d[n, :]

        # M-step: update beta
        beta = suff_stats + eta
        beta /= beta.sum(axis=1, keepdims=True)

    return {
        "beta": beta,
        "gammas": np.array(gammas),
        "vocab": vocab,
        "word2id": word2id,
        "K": K
    }

# ---------- Test on your data ----------

data = [
    "Blue Car", "Red Robot", "Red Airplane", "Red Robot", "Red Airplane",
    "Red Robot", "Red Airplane", "Red Robot", "Red Airplane", "Blue Train",
    "Red Robot", "Blue Boat", "Red Robot", "Red Airplane", "Red Robot",
    "Red Airplane", "Red Robot", "Red Airplane", "Red Robot", "Red Airplane"
]

# Single-document corpus: each token is a "word"
corpus = [data]

result = lda_variational_em(corpus, K=2, alpha=0.5, eta=0.5, n_iters=50, max_vi_iter=100)

beta = result["beta"]
gammas = result["gammas"]
vocab = result["vocab"]

print("Vocabulary:")
for i, w in enumerate(vocab):
    print(f"{i}: {w}")

print("\nTopic-word distributions (beta):")
for k in range(2):
    print(f"\nTopic {k}:")
    for i, w in enumerate(vocab):
        print(f"  {w}: {beta[k, i]:.3f}")

print("\nDocument-topic variational gamma (unnormalized):", gammas[0])
theta_est = gammas[0] / gammas[0].sum()
print("Document-topic proportions (theta):", theta_est)
