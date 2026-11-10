"""Popularity baseline module for sequential recommendation.

Strictly counts interactions from the training split only to avoid data leakage.
Provides:
  - build_popularity_ranking: Ranks items by interaction frequency in train_items.
  - popularity_recommendations: Returns top-k items, dynamically backfilling
    after excluding historical items for novel-item recommendation.
  - evaluate_popularity_split: Evaluates the baseline on validation or test splits.
"""

from collections import Counter
import math
from typing import Dict, List, Optional, Set, Tuple


def build_popularity_ranking(records: List[Dict]) -> List[int]:
    """Rank items using training interactions only.

    Args:
        records: List of user sequence dictionaries from sequences.jsonl.

    Returns:
        List of item IDs sorted by training frequency descending.
    """
    popularity = Counter()
    for record in records:
        if len(record.get("train_items", [])) >= 2:
            popularity.update(record["train_items"])
    return [item for item, _ in popularity.most_common()]


def popularity_recommendations(
    ranking: List[int],
    history: Set[int],
    k: int = 10,
    exclude_history: bool = False
) -> List[int]:
    """Return top-k popularity-ranked items.

    Args:
        ranking: Globally sorted list of items by training popularity.
        history: Set of item IDs the user has already interacted with.
        k: Number of recommendations to produce.
        exclude_history: If True, filters out items in history and backfills
            from the popularity list until k candidates are gathered.

    Returns:
        List of recommended item IDs (up to k).
    """
    if not exclude_history:
        return ranking[:k]

    recommendations = []
    for item in ranking:
        if item in history:
            continue
        recommendations.append(item)
        if len(recommendations) == k:
            break
    return recommendations


def compute_metrics(ranked_items: List[int], target: int) -> Tuple[int, float]:
    """Compute hit count and NDCG contribution for a single user target.

    Args:
        ranked_items: List of ranked item IDs.
        target: Ground truth next-item ID.

    Returns:
        (hit, ndcg) where hit is 1 if target in ranked_items else 0.
    """
    if target in ranked_items:
        rank = ranked_items.index(target) + 1
        ndcg = 1.0 / math.log2(rank + 1.0)
        return 1, ndcg
    return 0, 0.0


def evaluate_popularity_split(
    records: List[Dict],
    k: int = 10,
    split: str = "test"
) -> Dict:
    """Evaluate popularity baseline on the designated split.

    Args:
        records: List of user records from sequences.jsonl.
        k: Cut-off for top-k metrics.
        split: 'validation' or 'test'.

    Returns:
        Dictionary with repeat_aware and novel_item metric summaries.
    """
    if split not in {"validation", "test"}:
        raise ValueError(f"Invalid split '{split}'. Expected 'validation' or 'test'.")

    ranking = build_popularity_ranking(records)
    target_field = "validation_item" if split == "validation" else "test_item"

    repeat_hits = 0
    repeat_ndcg = 0.0
    novel_hits = 0
    novel_ndcg = 0.0
    repeat_users = 0
    novel_users = 0

    for record in records:
        if len(record.get("train_items", [])) < 2:
            continue

        history_items = list(record["train_items"])
        if split == "test":
            history_items.append(record["validation_item"])

        history = set(history_items)
        target = record[target_field]

        # 1. Repeat-aware task: no history masking
        rep_recs = popularity_recommendations(ranking, history, k=k, exclude_history=False)
        hit, ndcg = compute_metrics(rep_recs, target)
        repeat_hits += hit
        repeat_ndcg += ndcg
        repeat_users += 1

        # 2. Novel-item task: mask history and backfill candidates
        if target not in history:
            nov_recs = popularity_recommendations(ranking, history, k=k, exclude_history=True)
            hit, ndcg = compute_metrics(nov_recs, target)
            novel_hits += hit
            novel_ndcg += ndcg
            novel_users += 1

    return {
        "split": split,
        "k": k,
        "ranking_size": len(ranking),
        "repeat_aware": {
            "users": repeat_users,
            "hits": repeat_hits,
            "recall": repeat_hits / repeat_users if repeat_users else 0.0,
            "ndcg": repeat_ndcg / repeat_users if repeat_users else 0.0,
            "hit_rate": repeat_hits / repeat_users if repeat_users else 0.0,
        },
        "novel_item": {
            "users": novel_users,
            "hits": novel_hits,
            "recall": novel_hits / novel_users if novel_users else 0.0,
            "ndcg": novel_ndcg / novel_users if novel_users else 0.0,
            "hit_rate": novel_hits / novel_users if novel_users else 0.0,
        },
    }

