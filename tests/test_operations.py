import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from redis import RedisError

from caching.redis_products import fetch, preload, TTL
from forecasting.operations import build
from inventory.ledger import stock


class OperationsTests(unittest.TestCase):
    def test_stock(self):
        with tempfile.TemporaryDirectory() as path:
            db = Path(path) / "stock.sqlite3"
            self.assertIsNone(stock(10, db=db))
            self.assertEqual(stock(10, ("receipt", 5), db), 5)
            self.assertEqual(stock(10, ("sale", -3), db), 2)
            self.assertEqual(stock(10, ("sale", -3), db), 2)
            for movement in [("sale", -2), ("other", -3)]:
                with self.assertRaises(ValueError):
                    stock(10, movement, db)
            self.assertEqual(stock(10, db=db), 2)

    def test_forecast(self):
        rows = [(day * 86400000, "view", 1) for day in range(39)]
        rows += [(31 * 86400000, "transaction", 1)] * 2
        rows += [(37 * 86400000, "view", 2)]
        report = build(pd.DataFrame(rows, columns=["timestamp", "event", "itemid"]))
        self.assertEqual(report["items"]["1"]["transactions"], 1)
        self.assertEqual(report["items"]["1"]["views"], 7)
        self.assertEqual(report["metrics"]["views"]["active_training_items"], 1)
        self.assertEqual(report["metrics"]["views"]["previous_week_mae"], 0)
        self.assertIsNone(report["metrics"]["transactions"]["ema_mae"])

    @patch("caching.redis_products.client")
    def test_cache(self, client):
        redis = client.return_value
        pipe = redis.pipeline.return_value.__enter__.return_value
        pipe.execute.return_value = [True]
        catalog = {"1": {}, "2": {"name": "example"}}
        self.assertEqual(preload({"1": {"views": 2}, "2": {"views": 4}}, catalog, 1), 1)
        pipe.set.assert_called_once_with("team4b:catalog:v1:2", '{"name": "example"}', ex=TTL)
        redis.get.return_value = None
        self.assertEqual(fetch(2, lambda: catalog)[1], "miss")
        redis.get.return_value = '{"name": "example"}'
        self.assertEqual(fetch(2, None)[1], "hit")
        redis.get.side_effect = RedisError()
        self.assertEqual(fetch(2, lambda: catalog)[1], "bypass")
