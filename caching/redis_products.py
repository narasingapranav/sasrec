"""Cache only catalog metadata. Keep inventory out of Redis."""
import json
import os
from functools import lru_cache

from redis import Redis, RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

PREFIX = "team4b:catalog:v1:"
TTL = 900


@lru_cache(maxsize=1)
def client():
    return Redis.from_url(os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0"),
                          socket_connect_timeout=.25, socket_timeout=2,
                          retry=Retry(NoBackoff(), 0))


def fetch(item, catalog):
    key = PREFIX + str(item)
    try:
        payload = client().get(key)
        if payload:
            return json.loads(payload), "hit"
        product = catalog()[str(item)]
        client().set(key, json.dumps(product), ex=TTL)
        return product, "miss"
    except (RedisError, json.JSONDecodeError):
        return catalog()[str(item)], "bypass"


def preload(items, catalog, limit):
    ranked = sorted((k for k, v in items.items() if v.get("views", 0) > 0 and k in catalog),
                    key=lambda k: (-items[k]["views"], int(k)))[:limit]
    with client().pipeline(transaction=False) as pipe:
        for key in ranked:
            pipe.set(PREFIX + key, json.dumps(catalog[key]), ex=TTL)
        return sum(bool(ok) for ok in pipe.execute())
