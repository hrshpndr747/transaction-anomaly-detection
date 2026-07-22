from __future__ import annotations


class RuleEngine:
    def score(
        self,
        features: dict[str, float],
        amount: float,
    ) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []

        if features["amount_z_user"] >= 4.0:
            score += 0.35
            reasons.append("amount_far_above_user_history")
        if features["amount_ratio_user"] >= 8.0:
            score += 0.20
            reasons.append("large_amount_ratio")
        if amount >= 50000:
            score += 0.20
            reasons.append("very_high_absolute_amount")
        if features["new_device"] and features["amount_z_user"] >= 2.5:
            score += 0.25
            reasons.append("new_device_with_unusual_amount")
        if features["country_mismatch"]:
            score += 0.25
            reasons.append("account_and_ip_country_mismatch")
        if features["merchant_risk"] >= 0.85:
            score += 0.20
            reasons.append("high_risk_merchant")
        if features["tx_count_60s"] >= 4:
            score += 0.25
            reasons.append("high_transaction_velocity")

        return min(score, 1.0), reasons
