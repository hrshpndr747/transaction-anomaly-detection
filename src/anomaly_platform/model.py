from __future__ import annotations

from collections import deque
from math import exp

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class RollingIsolationForest:
    FEATURE_ORDER = (
        "log_amount",
        "amount_z_user",
        "amount_ratio_user",
        "seconds_since_last_log",
        "tx_count_60s",
        "tx_count_5m",
        "new_device",
        "country_mismatch",
        "merchant_risk",
        "is_card_present",
        "channel_code",
        "hour_sin",
        "hour_cos",
    )

    def __init__(
        self,
        seed: int = 42,
        warmup: int = 300,
        window_size: int = 2500,
        retrain_interval: int = 750,
        contamination: float = 0.03,
    ) -> None:
        self.warmup = warmup
        self.retrain_interval = retrain_interval
        self.buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self.seen = 0
        self.fitted = False
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            n_estimators=60,
            max_samples=256,
            contamination=contamination,
            random_state=seed,
            n_jobs=1,
        )

    def _vector(self, features: dict[str, float]) -> np.ndarray:
        return np.asarray(
            [features[name] for name in self.FEATURE_ORDER],
            dtype=float,
        )

    def update_and_score(self, features: dict[str, float]) -> float:
        vector = self._vector(features)
        self.buffer.append(vector)
        self.seen += 1

        should_fit = (
            len(self.buffer) >= self.warmup
            and (not self.fitted or self.seen % self.retrain_interval == 0)
        )
        if should_fit:
            matrix = np.vstack(self.buffer)
            scaled = self.scaler.fit_transform(matrix)
            self.model.fit(scaled)
            self.fitted = True

        if not self.fitted:
            return 0.0

        scaled_vector = self.scaler.transform(vector.reshape(1, -1))
        raw_anomaly = -float(self.model.decision_function(scaled_vector)[0])
        probability_like_score = 1.0 / (1.0 + exp(-8.0 * raw_anomaly))
        return float(np.clip(probability_like_score, 0.0, 1.0))
