"""
Shared feature engineering for fraud scoring.

The same compute_features()/update_state() pair is used by the offline training
script (backed by InMemoryAccountStore) and the live streaming consumer (backed
by RedisAccountStore) so the model is trained on exactly the features it will
see in production -- avoiding train/serve skew, one of the most common ways
real-time fraud models silently underperform their offline metrics.
"""
import math
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

from fraud_aml import config
from fraud_aml.geo_utils import haversine_km

FEATURE_COLUMNS = [
    "amount",
    "amount_zscore",
    "velocity_count_10min",
    "geo_velocity_kmh",
    "is_new_device",
    "hour_sin",
    "hour_cos",
    "channel_is_cnp",
]


class AccountStateStore(ABC):
    """Interface both InMemoryAccountStore (training) and RedisAccountStore (serving) implement."""

    @abstractmethod
    def get_amount_stats(self, account_id: str) -> tuple:
        """Returns (n, mean, std) of prior transaction amounts for this account."""

    @abstractmethod
    def update_amount_stats(self, account_id: str, amount: float) -> None:
        ...

    @abstractmethod
    def get_last_location(self, account_id: str) -> Optional[tuple]:
        """Returns (lat, lon, epoch_seconds) of the account's last transaction, or None."""

    @abstractmethod
    def set_last_location(self, account_id: str, lat: float, lon: float, epoch_seconds: float) -> None:
        ...

    @abstractmethod
    def record_txn_time(self, account_id: str, epoch_seconds: float) -> None:
        ...

    @abstractmethod
    def get_velocity_count(self, account_id: str, now_epoch: float, window_minutes: int) -> int:
        ...

    @abstractmethod
    def is_known_device(self, account_id: str, device_id: str) -> bool:
        ...

    @abstractmethod
    def add_device(self, account_id: str, device_id: str) -> None:
        ...

    @abstractmethod
    def record_wire_txn(self, account_id: str, epoch_seconds: float, amount: float, txn_id: str) -> None:
        ...

    @abstractmethod
    def get_recent_wire_txns(self, account_id: str, now_epoch: float, window_hours: int) -> list:
        """Returns [{'amount': float}, ...] for prior wire/ACH txns within the window."""


class InMemoryAccountStore(AccountStateStore):
    """Pure-Python account state for offline batch feature computation (training)."""

    def __init__(self):
        self._amount_stats = {}   # account_id -> [n, mean, M2] (Welford)
        self._last_loc = {}       # account_id -> (lat, lon, epoch)
        self._txn_times = {}      # account_id -> list[epoch]
        self._devices = {}        # account_id -> set[device_id]
        self._wire_txns = {}      # account_id -> list[(epoch, amount, txn_id)]

    def get_amount_stats(self, account_id):
        n, mean, m2 = self._amount_stats.get(account_id, (0, 0.0, 0.0))
        std = math.sqrt(m2 / n) if n > 1 else 0.0
        return n, mean, std

    def update_amount_stats(self, account_id, amount):
        n, mean, m2 = self._amount_stats.get(account_id, (0, 0.0, 0.0))
        n += 1
        delta = amount - mean
        mean += delta / n
        m2 += delta * (amount - mean)
        self._amount_stats[account_id] = (n, mean, m2)

    def get_last_location(self, account_id):
        return self._last_loc.get(account_id)

    def set_last_location(self, account_id, lat, lon, epoch_seconds):
        self._last_loc[account_id] = (lat, lon, epoch_seconds)

    def record_txn_time(self, account_id, epoch_seconds):
        self._txn_times.setdefault(account_id, []).append(epoch_seconds)

    def get_velocity_count(self, account_id, now_epoch, window_minutes):
        cutoff = now_epoch - window_minutes * 60
        times = self._txn_times.get(account_id, [])
        return sum(1 for t in times if t >= cutoff)

    def is_known_device(self, account_id, device_id):
        return device_id in self._devices.get(account_id, set())

    def add_device(self, account_id, device_id):
        self._devices.setdefault(account_id, set()).add(device_id)

    def record_wire_txn(self, account_id, epoch_seconds, amount, txn_id):
        self._wire_txns.setdefault(account_id, []).append((epoch_seconds, amount, txn_id))

    def get_recent_wire_txns(self, account_id, now_epoch, window_hours):
        cutoff = now_epoch - window_hours * 3600
        return [{"amount": a} for (t, a, _) in self._wire_txns.get(account_id, []) if t >= cutoff]


def _to_epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return ts.timestamp()


def compute_features(txn: dict, store: AccountStateStore) -> dict:
    """Computes model input features for `txn` using only state recorded BEFORE this
    transaction (no leakage). Caller must call update_state() after scoring to commit it.
    """
    account_id = txn["account_id"]
    now_epoch = _to_epoch(txn["event_ts"])
    amount = float(txn["amount"])

    n, mean, std = store.get_amount_stats(account_id)
    amount_zscore = (amount - mean) / std if n >= 3 and std > 0 else 0.0

    velocity_count = store.get_velocity_count(account_id, now_epoch, config.VELOCITY_WINDOW_MINUTES)

    last_loc = store.get_last_location(account_id)
    if last_loc is not None:
        last_lat, last_lon, last_epoch = last_loc
        dt_hours = max((now_epoch - last_epoch) / 3600.0, 1e-6)
        dist_km = haversine_km(last_lat, last_lon, txn["geo_lat"], txn["geo_lon"])
        geo_velocity_kmh = dist_km / dt_hours
    else:
        geo_velocity_kmh = 0.0

    is_new_device = 0 if store.is_known_device(account_id, txn["device_id"]) else 1

    hour = datetime.fromtimestamp(now_epoch).hour if not isinstance(txn["event_ts"], str) else datetime.fromisoformat(txn["event_ts"]).hour
    hour_sin = math.sin(2 * math.pi * hour / 24)
    hour_cos = math.cos(2 * math.pi * hour / 24)

    channel_is_cnp = 1 if txn.get("channel") == "card_not_present" else 0

    return {
        "amount": amount,
        "amount_zscore": amount_zscore,
        "velocity_count_10min": velocity_count,
        "geo_velocity_kmh": min(geo_velocity_kmh, 20000.0),  # cap so a single bad GPS point can't blow up scaling
        "is_new_device": is_new_device,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "channel_is_cnp": channel_is_cnp,
    }


def update_state(txn: dict, store: AccountStateStore) -> None:
    """Commits `txn` into the account's state. Call AFTER compute_features()/scoring."""
    account_id = txn["account_id"]
    now_epoch = _to_epoch(txn["event_ts"])

    store.update_amount_stats(account_id, float(txn["amount"]))
    store.record_txn_time(account_id, now_epoch)
    store.set_last_location(account_id, txn["geo_lat"], txn["geo_lon"], now_epoch)
    store.add_device(account_id, txn["device_id"])

    if txn.get("channel") in ("wire_transfer", "ach_transfer"):
        store.record_wire_txn(account_id, now_epoch, float(txn["amount"]), txn["transaction_id"])
