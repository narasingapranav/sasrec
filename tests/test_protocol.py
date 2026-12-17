"""Regression tests for data cleaning, ranking and matched training."""
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.run_grid import paired_differences, set_seed
from recommendation import preprocessing
from recommendation.adaptive_fusion import AdaptiveContextSASRec
from recommendation.dataset import SASRecDataset
from recommendation.evaluate_adaptive import evaluation_example, evaluate_records, load_neural_weights
from recommendation.evaluate_candidate_protocol import sample_candidates, evaluate_100_candidate_protocol
from recommendation.sasrec import SASRec


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.row = dict(train_items=[1, 2], train_hours=[0, 1], train_weekdays=[3, 4],
                        train_events=["view", "view"], validation_item=3, validation_hour=12,
                        validation_weekday=6, validation_event="addtocart", test_item=3)

    def test_cleaning(self):
        csv = self.root / "events.csv"
        csv.write_text("""timestamp,visitorid,event,itemid,transactionid
7200000,1,transaction,3,1
0,1,view,1,
0,1,view,1,
3600000,1,view,1,
7200000,1,transaction,3,2
-1,1,view,4,
x,1,view,2,
1,1,other,1,
1,2,view,1,
1,2,view,1,
2,2,view,1,
""")
        with patch.object(preprocessing, "EVENTS_FILE", csv), patch.object(
            preprocessing, "PROCESSED_DIR", self.root
        ):
            preprocessing.run_preprocessing()
        data = json.loads((self.root / "sequences.jsonl").read_text())
        meta = json.loads((self.root / "metadata.json").read_text())
        self.assertEqual((meta["invalid_rows"], meta["duplicates_removed"], meta["unsupported_events"]), (2, 2, 1))
        self.assertEqual(data["train_items"], [1, 1])
        self.assertEqual(data["train_hours"], [5, 6])
        self.assertEqual((data["validation_hour"], data["validation_weekday"]), (7, 3))
        self.assertEqual(data["test_item"], data["validation_item"])

    def test_observed_context_only(self):
        self.assertEqual(evaluation_example(self.row, "validation")[0], [1, 2])
        expected = ([1, 2, 3], [0, 1, 12], [3, 4, 6], ["view", "view", "addtocart"], 3)
        self.assertEqual(evaluation_example(dict(self.row, test_hour=99, test_event="bad"), "test"), expected)
        del self.row["validation_hour"]
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            evaluation_example(self.row, "test")

    def test_sampling(self):
        def sample():
            return sample_candidates([1, 2, 3], 3, 102, random.Random(7))
        self.assertEqual(sample(), sample())
        self.assertEqual(set(sample()), set(range(3, 103)))
        with self.assertRaises(ValueError):
            sample_candidates([1, 2, 3], 3, 101, random.Random(7))

    def test_same_cohort_and_inputs(self):
        records = [dict(train_items=[1]), self.row]
        model = AdaptiveContextSASRec(num_items=103, variant="fixed")
        observed = []
        model.register_forward_pre_hook(lambda _, args: observed.append([int(x[0, -1]) for x in args]))
        full = evaluate_records(model, records, split="test", progress=False)
        sampled = evaluate_100_candidate_protocol(model, records, 103)
        self.assertEqual(full["evaluation_users"], sampled["num_evaluated_users"])
        self.assertEqual(full["novel_item"]["users"], 0)
        self.assertEqual(observed, [[3, 13, 7, 2, 2]] * 2)

    def test_legacy_weights(self):
        model = AdaptiveContextSASRec(10)
        state = model.state_dict()
        del state["popularity_scores"]
        load_neural_weights(model, state)
        del state["gate.gate_linear.weight"]
        with self.assertRaises(RuntimeError):
            load_neural_weights(model, state)

    def test_padding(self):
        model = SASRec(10, max_seq_len=4).eval()
        with torch.no_grad():
            seq = torch.tensor([[0, 0, 1, 2], [0, 0, 0, 3]])
            initial = model(seq)
            model.position_embedding.weight[:2].normal_(0, 100)
            torch.testing.assert_close(initial, model(seq))
            self.assertTrue(torch.isfinite(initial).all())

    def test_seed_controls(self):
        path = self.root / "rows"
        path.write_text(json.dumps(self.row))
        dataset = SASRecDataset(path, 4, return_context=True)
        def run(variant):
            set_seed(43)
            model = AdaptiveContextSASRec(4, variant=variant)
            set_seed(43)
            dataset.reset_sampling(43)
            outputs = []
            for _ in range(2):
                dataset.resample_negatives()
                outputs.append((dataset.negatives_tensor.clone(), model.sasrec(torch.tensor([[1, 2]]))))
            return outputs
        torch.testing.assert_close(run("fixed"), run("adaptive"))
        with self.assertRaises(ValueError):
            SASRecDataset(path, 2)

    def test_difference_sign(self):
        rows = [dict(variant=name, seed=2, **{
            task: dict(recall=value, ndcg=value) for task in ("repeat_aware", "novel_item")
        }) for name, value in [("fixed", 0.5), ("adaptive", 0.25)]]
        self.assertEqual(paired_differences(rows)[0]["repeat_aware_recall"], -0.25)


if __name__ == "__main__":
    unittest.main()
