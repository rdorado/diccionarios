from collections import Counter, defaultdict

# Standard UD closed-class tags typically available via small lexicons or heuristics
DEFAULT_KNOWN_TAGS = {
    "ADP",  # Prepositions / postpositions
    "DET",  # Determiners
    "PRON",  # Pronouns
    "AUX",  # Auxiliary verbs
    "CCONJ",  # Coordinating conjunctions
    "SCONJ",  # Subordinating conjunctions
    "PART",  # Particles (e.g., infinitive 'to', negation 'not')
    "PUNCT",  # Punctuation
}


def parse_conllu(filepath):
  """
    Parses a Universal Dependencies .conllu file into sentences of (form, upos) tuples.
    Skips comment lines, multi-word token ranges (e.g., '1-2'), and empty nodes (e.g., '1.1').
    """
  sentences = []
  current_sent = []

  with open(filepath, "r", encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line:
        if current_sent:
          sentences.append(current_sent)
          current_sent = []
        continue

      if line.startswith("#"):
        continue

      cols = line.split("\t")
      if len(cols) < 4:
        continue

      token_id = cols[0]
      # Skip multi-word tokens (1-2) and empty nodes (2.1)
      if "-" in token_id or "." in token_id:
        continue

      form = cols[1]
      upos = cols[3]
      current_sent.append((form, upos))

  if current_sent:
    sentences.append(current_sent)

  return sentences


def mask_partial_tags(
    sentences, known_tags=DEFAULT_KNOWN_TAGS, reveal_ratio=1.0, seed=42
):
  """
    Masks out tags not in `known_tags` as 'UNK'.
    Optionally supports partial coverage (e.g., reveal_ratio=0.8 masks 20% of known tags).
    """
  import random

  rng = random.Random(seed)

  masked_sentences = []
  for sent in sentences:
    masked_sent = []
    for form, upos in sent:
      if upos in known_tags and (
          reveal_ratio >= 1.0 or rng.random() <= reveal_ratio
      ):
        masked_sent.append((form, upos))
      else:
        masked_sent.append((form, "UNK"))
    masked_sentences.append(masked_sent)

  return masked_sentences


def build_candidate_pool(
    gold_sentences, known_tags=DEFAULT_KNOWN_TAGS, min_eval_freq=1
):
  """
    Extracts candidate word types from gold sentences that do NOT belong to `known_tags`.
    Assigns each candidate word type its most frequent gold UPOS tag for type-level evaluation.

    Returns:
        eval_candidates: list of lowercase word strings
        eval_gold_tags: list of corresponding majority gold UPOS tags
    """
  tag_counts = defaultdict(Counter)

  for sent in gold_sentences:
    for form, upos in sent:
      w = form.lower()
      tag_counts[w][upos] += 1

  eval_candidates = []
  eval_gold_tags = []

  for word, counts in sorted(tag_counts.items()):
    total = sum(counts.values())
    if total < min_eval_freq:
      continue

    majority_tag, _ = counts.most_common(1)[0]

    # Exclude words whose primary role is already in the known closed-class set
    if majority_tag not in known_tags and majority_tag not in {"SYM", "X"}:
      eval_candidates.append(word)
      eval_gold_tags.append(majority_tag)

  return eval_candidates, eval_gold_tags