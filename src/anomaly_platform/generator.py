from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np

from .schemas import Transaction


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    account_country: str
    typical_amount: float
    amount_sigma: float
    primary_device: str
    preferred_channel: str


class SyntheticTransactionGenerator:
    COUNTRIES = ("IN", "IN", "IN", "IN", "BD", "NP", "SG", "AE")
    CATEGORIES = {
        "grocery": 0.08,
        "fuel": 0.10,
        "restaurant": 0.14,
        "travel": 0.32,
        "electronics": 0.45,
        "gaming": 0.50,
        "jewellery": 0.70,
        "crypto_exchange": 0.90,
    }
    CHANNELS = ("upi", "card", "net_banking", "wallet")

    def __init__(
        self,
        seed: int = 42,
        n_users: int = 250,
        anomaly_rate: float = 0.025,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.anomaly_rate = anomaly_rate
        self.current_time = datetime.now(timezone.utc) - timedelta(hours=6)
        self.users = self._make_users(n_users)

    def _make_users(self, n_users: int) -> list[UserProfile]:
        users: list[UserProfile] = []
        for index in range(n_users):
            country = str(self.rng.choice(self.COUNTRIES))
            typical_amount = float(self.rng.lognormal(mean=6.4, sigma=0.65))
            users.append(
                UserProfile(
                    user_id=f"user_{index:04d}",
                    account_country=country,
                    typical_amount=typical_amount,
                    amount_sigma=float(self.rng.uniform(0.35, 0.9)),
                    primary_device=f"device_{index:04d}_main",
                    preferred_channel=str(self.rng.choice(self.CHANNELS)),
                )
            )
        return users

    def _normal_amount(self, user: UserProfile) -> float:
        amount = self.rng.lognormal(
            mean=np.log(max(user.typical_amount, 1.0)),
            sigma=user.amount_sigma,
        )
        return round(float(np.clip(amount, 20.0, 30000.0)), 2)

    def next_transaction(self) -> Transaction:
        user = self.users[int(self.rng.integers(0, len(self.users)))]
        self.current_time += timedelta(seconds=int(self.rng.integers(1, 7)))

        category = str(self.rng.choice(list(self.CATEGORIES)))
        merchant_risk = float(
            np.clip(
                self.CATEGORIES[category] + self.rng.normal(0, 0.06),
                0.0,
                1.0,
            )
        )
        channel = (
            user.preferred_channel
            if self.rng.random() < 0.75
            else str(self.rng.choice(self.CHANNELS))
        )
        amount = self._normal_amount(user)
        device_id = user.primary_device
        ip_country = user.account_country
        anomaly_type = "normal"
        is_anomaly = int(self.rng.random() < self.anomaly_rate)

        if is_anomaly:
            anomaly_type = str(
                self.rng.choice(
                    (
                        "amount_spike",
                        "account_takeover",
                        "country_mismatch",
                        "high_risk_merchant",
                    )
                )
            )
            if anomaly_type == "amount_spike":
                amount = round(
                    float(
                        np.clip(
                            user.typical_amount * self.rng.uniform(12, 45),
                            5000,
                            250000,
                        )
                    ),
                    2,
                )
            elif anomaly_type == "account_takeover":
                device_id = f"unknown_{uuid4().hex[:8]}"
                ip_country = str(
                    self.rng.choice(
                        [c for c in self.COUNTRIES if c != user.account_country]
                    )
                )
                amount = round(
                    float(
                        np.clip(
                            user.typical_amount * self.rng.uniform(5, 18),
                            2500,
                            150000,
                        )
                    ),
                    2,
                )
            elif anomaly_type == "country_mismatch":
                ip_country = str(
                    self.rng.choice(
                        [c for c in self.COUNTRIES if c != user.account_country]
                    )
                )
                amount = round(amount * float(self.rng.uniform(2, 6)), 2)
            elif anomaly_type == "high_risk_merchant":
                category = "crypto_exchange"
                merchant_risk = float(self.rng.uniform(0.88, 1.0))
                amount = round(amount * float(self.rng.uniform(4, 14)), 2)

        merchant_id = f"{category}_{int(self.rng.integers(1, 101)):03d}"
        is_card_present = channel == "card" and self.rng.random() < 0.55

        return Transaction(
            transaction_id=str(uuid4()),
            event_time=self.current_time,
            user_id=user.user_id,
            merchant_id=merchant_id,
            merchant_category=category,
            amount=amount,
            currency="INR",
            channel=channel,
            device_id=device_id,
            account_country=user.account_country,
            ip_country=ip_country,
            merchant_risk=round(merchant_risk, 4),
            is_card_present=is_card_present,
            label_is_anomaly=is_anomaly,
            anomaly_type=anomaly_type,
        )
