import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def evaluate_noun_candidates(
    words, gold_tags, preds, scores, oov_mask, noun_tags=("NOUN", "PROPN")
):
  y_true = np.array([1 if t in noun_tags else 0 for t in gold_tags], dtype=int)

  p, r, f1, _ = precision_recall_fscore_support(
      y_true, preds, average="binary", zero_division=0
  )
  pr_auc = average_precision_score(y_true, scores)

  # Slice: OOV performance
  oov_p, oov_r, oov_f1, _ = precision_recall_fscore_support(
      y_true[oov_mask], preds[oov_mask], average="binary", zero_division=0
  )

  # Slice: Confusion rates from ADJ and VERB false positives
  gold_arr = np.array(gold_tags)
  adj_mask = gold_arr == "ADJ"
  verb_mask = gold_arr == "VERB"

  adj_fp_rate = np.mean(preds[adj_mask] == 1) if np.any(adj_mask) else 0.0
  verb_fp_rate = np.mean(preds[verb_mask] == 1) if np.any(verb_mask) else 0.0

  return {
      "Precision": round(float(p), 4),
      "Recall": round(float(r), 4),
      "F1": round(float(f1), 4),
      "PR_AUC": round(float(pr_auc), 4),
      "OOV_F1": round(float(oov_f1), 4),
      "OOV_Count": int(np.sum(oov_mask)),
      "ADJ_FalsePos_Rate": round(float(adj_fp_rate), 4),
      "VERB_FalsePos_Rate": round(float(verb_fp_rate), 4),
  }
