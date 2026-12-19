from scipy.stats import binom

def main():
    n = 100  # number of trials
    p = 0.5  # probability of success
    k = 50  # number of successes

    # Calculate the probability of getting exactly k successes
    prob = binom.pmf(k, n, p)
    print(f"Probability of getting exactly {k} successes in {n} trials: {prob}")
    prob = binom.cdf(k, n, p, loc=0)
    print(f"Probability of getting at most {k} successes in {n} trials: {prob}")

if __name__ == "__main__":
    main()