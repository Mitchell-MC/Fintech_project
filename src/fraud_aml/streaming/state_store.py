"""Redis-backed implementation of AccountStateStore for the live streaming consumer.

Redis holds only small, bounded per-account state (running mean/std, last
location, a windowed set of recent timestamps/wire amounts, and a device set) --
not the full event history -- which is what makes stateful streaming aggregation
cheap enough to do per-event instead of re-scanning a table.
"""
import math

import redis

from fraud_aml import config
from fraud_aml.features import AccountStateStore


class RedisAccountStore(AccountStateStore):
    def __init__(self, client: redis.Redis = None):
        self.r = client or redis.Redis(
            host=config.REDIS_HOST, port=config.REDIS_PORT, db=config.REDIS_DB, decode_responses=True,
        )

    # -- amount stats (Welford, stored as 3 hash fields) --
    def get_amount_stats(self, account_id):
        key = f"acct:{account_id}:amount_stats"
        vals = self.r.hmget(key, "n", "mean", "m2")
        if vals[0] is None:
            return 0, 0.0, 0.0
        n, mean, m2 = int(vals[0]), float(vals[1]), float(vals[2])
        std = math.sqrt(m2 / n) if n > 1 else 0.0
        return n, mean, std

    def update_amount_stats(self, account_id, amount):
        key = f"acct:{account_id}:amount_stats"
        n, mean, m2_std = self.get_amount_stats(account_id)
        m2 = (m2_std ** 2) * n if n > 1 else 0.0
        n += 1
        delta = amount - mean
        mean += delta / n
        m2 += delta * (amount - mean)
        self.r.hset(key, mapping={"n": n, "mean": mean, "m2": m2})

    # -- last location --
    def get_last_location(self, account_id):
        key = f"acct:{account_id}:last_loc"
        vals = self.r.hmget(key, "lat", "lon", "epoch")
        if vals[0] is None:
            return None
        return float(vals[0]), float(vals[1]), float(vals[2])

    def set_last_location(self, account_id, lat, lon, epoch_seconds):
        key = f"acct:{account_id}:last_loc"
        self.r.hset(key, mapping={"lat": lat, "lon": lon, "epoch": epoch_seconds})

    # -- velocity window (ZSET of txn timestamps) --
    def record_txn_time(self, account_id, epoch_seconds):
        key = f"acct:{account_id}:txn_times"
        self.r.zadd(key, {str(epoch_seconds): epoch_seconds})
        self.r.zremrangebyscore(key, 0, epoch_seconds - config.VELOCITY_WINDOW_MINUTES * 60 - 1)
        self.r.expire(key, config.VELOCITY_WINDOW_MINUTES * 60 * 2)

    def get_velocity_count(self, account_id, now_epoch, window_minutes):
        key = f"acct:{account_id}:txn_times"
        cutoff = now_epoch - window_minutes * 60
        return self.r.zcount(key, cutoff, now_epoch)

    # -- device set --
    def is_known_device(self, account_id, device_id):
        key = f"acct:{account_id}:devices"
        return bool(self.r.sismember(key, device_id))

    def add_device(self, account_id, device_id):
        key = f"acct:{account_id}:devices"
        self.r.sadd(key, device_id)

    # -- wire/ACH structuring window (ZSET keyed by txn_id, score = epoch, value carries amount) --
    def record_wire_txn(self, account_id, epoch_seconds, amount, txn_id):
        key = f"acct:{account_id}:wire_txns"
        member = f"{txn_id}:{amount}"
        self.r.zadd(key, {member: epoch_seconds})
        self.r.zremrangebyscore(key, 0, epoch_seconds - config.STRUCTURING_WINDOW_HOURS * 3600 - 1)
        self.r.expire(key, config.STRUCTURING_WINDOW_HOURS * 3600 * 2)

    def get_recent_wire_txns(self, account_id, now_epoch, window_hours):
        key = f"acct:{account_id}:wire_txns"
        cutoff = now_epoch - window_hours * 3600
        members = self.r.zrangebyscore(key, cutoff, now_epoch)
        out = []
        for m in members:
            _, _, amount_str = m.rpartition(":")
            out.append({"amount": float(amount_str)})
        return out
