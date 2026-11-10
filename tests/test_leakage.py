"""Unit test verifying that test and validation split data never leaks into candidate generation."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from recommendation.popularity import (
    build_popularity_ranking,
    popularity_recommendations,
    evaluate_popularity_split,
)


def test_no_test_leakage_in_ranking():
    """Verify that build_popularity_ranking only reads train_items."""
    base_records = [
        {"visitorid": 1, "train_items": [1, 2, 3], "validation_item": 4, "test_item": 5},
        {"visitorid": 2, "train_items": [1, 2], "validation_item": 6, "test_item": 7},
    ]

    base_ranking = build_popularity_ranking(base_records)

    # Poison validation and test items with high-frequency dummy IDs
    poisoned_records = copy.deepcopy(base_records)
    poisoned_records[0]["test_item"] = 999
    poisoned_records[0]["validation_item"] = 999
    poisoned_records[1]["test_item"] = 999
    poisoned_records[1]["validation_item"] = 999

    poisoned_ranking = build_popularity_ranking(poisoned_records)

    assert base_ranking == poisoned_ranking, "Leakage detected: test/validation items affected global popularity!"
    assert 999 not in poisoned_ranking, "Leakage detected: poisoned test item appeared in ranking!"
    print("TC-L01 Passed: Popularity ranking is 100% invariant to validation/test interactions.")


def test_candidate_generation_isolation():
    """Verify candidate recommendations are derived strictly from ranking and past history."""
    ranking = [10, 20, 30, 40, 50]
    past_history = {10, 20}
    test_target = 60

    # Repeat-aware candidates
    cands_rep = popularity_recommendations(ranking, history=past_history, k=3, exclude_history=False)
    assert cands_rep == [10, 20, 30]

    # Novel-item candidates (must backfill past 10, 20)
    cands_nov = popularity_recommendations(ranking, history=past_history, k=3, exclude_history=True)
    assert cands_nov == [30, 40, 50]
    assert test_target not in cands_nov

    print("TC-L02 Passed: Candidate pool generated with strict past-history isolation.")


if __name__ == "__main__":
    test_no_test_leakage_in_ranking()
    test_candidate_generation_isolation()
    print("ALL LEAKAGE TESTS PASSED SUCCESSFULLY!")

