from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    event_time: datetime
    user_id: str
    merchant_id: str
    merchant_category: str
    amount: float
    currency: str
    channel: str
    device_id: str
    account_country: str
    ip_country: str
    merchant_risk: float
    is_card_present: bool
    label_is_anomaly: int
    anomaly_type: str

    def to_dict(self) -> dict:
        record = asdict(self)
        record["event_time"] = self.event_time.isoformat()
        return record
