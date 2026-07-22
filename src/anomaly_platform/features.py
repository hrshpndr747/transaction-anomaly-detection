from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime
from math import cos, log1p, pi, sin
from statistics import fmean, pstdev

from .schemas import Transaction


class StatefulFeatureBuilder:
    def __init__(self) -> None:
        self.amount_history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=50)
        )
        self.time_history: dict[str, deque[datetime]] = defaultdict(
            lambda: deque(maxlen=100)
        )
        self.known_devices: dict[str, set[str]] = defaultdict(set)

    def transform(self, tx: Transaction) -> dict[str, float]:
        amounts = self.amount_history[tx.user_id]
        times = self.time_history[tx.user_id]
        known_devices = self.known_devices[tx.user_id]

        if len(amounts) >= 5:
            mean_amount = fmean(amounts)
            std_amount = max(pstdev(amounts), 1.0)
            amount_z_user = (tx.amount - mean_amount) / std_amount
            amount_ratio_user = tx.amount / max(mean_amount, 1.0)
        else:
            amount_z_user = 0.0
            amount_ratio_user = 1.0

        seconds_since_last = (
            (tx.event_time - times[-1]).total_seconds() if times else 86400.0
        )
        tx_count_60s = sum(
            (tx.event_time - timestamp).total_seconds() <= 60 for timestamp in times
        )
        tx_count_5m = sum(
            (tx.event_time - timestamp).total_seconds() <= 300 for timestamp in times
        )

        hour = tx.event_time.hour + tx.event_time.minute / 60
        channel_code = {
            "upi": 0.0,
            "card": 1.0,
            "net_banking": 2.0,
            "wallet": 3.0,
        }.get(tx.channel, -1.0)

        features = {
            "log_amount": log1p(tx.amount),
            "amount_z_user": float(amount_z_user),
            "amount_ratio_user": float(amount_ratio_user),
            "seconds_since_last_log": log1p(max(seconds_since_last, 0.0)),
            "tx_count_60s": float(tx_count_60s),
            "tx_count_5m": float(tx_count_5m),
            "new_device": float(bool(known_devices) and tx.device_id not in known_devices),
            "country_mismatch": float(tx.ip_country != tx.account_country),
            "merchant_risk": float(tx.merchant_risk),
            "is_card_present": float(tx.is_card_present),
            "channel_code": channel_code,
            "hour_sin": sin(2 * pi * hour / 24),
            "hour_cos": cos(2 * pi * hour / 24),
        }

        amounts.append(tx.amount)
        times.append(tx.event_time)
        known_devices.add(tx.device_id)
        return features
