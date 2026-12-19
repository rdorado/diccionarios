from data_loader import DEFAULT_KNOWN_TAGS, build_candidate_pool, mask_partial_tags, parse_conllu
from evaluate import evaluate_noun_candidates
from features import HybridSyntacticVectorizer
from strategies import HybridWardNounStrategy, SeededLabelSpreadingStrategy

# 1. Load UD train and dev/test files (e.g., UD_English-EWT)
raw_train = parse_conllu("en_ewt-ud-train.conllu")
raw_dev = parse_conllu("en_ewt-ud-dev.conllu")

# 2. Mask non-closed-class tags in training data
train_masked = mask_partial_tags(
    raw_train, known_tags=DEFAULT_KNOWN_TAGS, reveal_ratio=1.0
)

# 3. Build evaluation candidate pool from Dev (or Test)
eval_candidates, eval_gold_tags = build_candidate_pool(
    raw_dev, known_tags=DEFAULT_KNOWN_TAGS, min_eval_freq=1
)

# 4. Fit hybrid vectorizer + OOV suffix centroids and transform candidates
vectorizer = HybridSyntacticVectorizer(
    window_offsets=(-2, -1, 1, 2), svd_dim=64, min_word_freq=5
)
vectorizer.fit(train_masked)
X_eval, oov_mask = vectorizer.transform_words(eval_candidates)

# 5. Evaluate strategies
for name, strategy in [
    ("Hybrid_Ward", HybridWardNounStrategy(n_clusters=30, noun_threshold=0.25)),
    ("Label_Spreading", SeededLabelSpreadingStrategy(prob_threshold=0.5)),
]:
  preds, scores = strategy.fit_predict_scores(X_eval)
  metrics = evaluate_noun_candidates(
      eval_candidates, eval_gold_tags, preds, scores, oov_mask
  )
  print(f"{name}: {metrics}")