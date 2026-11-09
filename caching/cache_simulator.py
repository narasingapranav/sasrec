import collections
from typing import List, Dict, Set


class PredictiveCacheSimulator:
    """Simulates cache eviction and preloading strategies (LRU, LFU, Predictive)."""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity

    def simulate_lru(self, request_stream: List[int]) -> Dict[str, float]:
        cache = collections.OrderedDict()
        hits, misses = 0, 0

        for item in request_stream:
            if item in cache:
                hits += 1
                cache.move_to_end(item)
            else:
                misses += 1
                if len(cache) >= self.capacity:
                    cache.popitem(last=False)
                cache[item] = True

        total = hits + misses
        return {
            "policy": "LRU",
            "capacity": self.capacity,
            "total_requests": total,
            "hits": hits,
            "misses": misses,
            "hit_ratio": hits / total if total > 0 else 0.0,
        }

    def simulate_predictive_cache(
        self,
        request_stream: List[int],
        preloaded_items: List[int]
    ) -> Dict[str, float]:
        """Preloads top predicted items into cache, then uses LRU for incoming traffic."""
        cache = collections.OrderedDict()
        # Preload top items
        for item in preloaded_items[: self.capacity]:
            cache[item] = True

        hits, misses = 0, 0

        for item in request_stream:
            if item in cache:
                hits += 1
                cache.move_to_end(item)
            else:
                misses += 1
                if len(cache) >= self.capacity:
                    cache.popitem(last=False)
                cache[item] = True

        total = hits + misses
        return {
            "policy": "Predictive+LRU",
            "capacity": self.capacity,
            "preloaded_count": min(len(preloaded_items), self.capacity),
            "total_requests": total,
            "hits": hits,
            "misses": misses,
            "hit_ratio": hits / total if total > 0 else 0.0,
        }
