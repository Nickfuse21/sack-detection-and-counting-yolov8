from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    weights: str = os.getenv("SACKCOUNT_WEIGHTS", "models/sack-demo.pt")
    runs_dir: Path = Path(os.getenv("SACKCOUNT_RUNS", "runs"))
    max_upload_mb: int = int(os.getenv("SACKCOUNT_MAX_UPLOAD_MB", "500"))
    webhook_url: str = os.getenv("SACKCOUNT_WEBHOOK_URL", "")
    webhook_secret: str = os.getenv("SACKCOUNT_WEBHOOK_SECRET", "")
    api_key: str = os.getenv("SACKCOUNT_API_KEY", "")
    reconnect_max_s: float = float(os.getenv("SACKCOUNT_RECONNECT_MAX_S", "600"))
    conf: float = float(os.getenv("SACKCOUNT_CONF", "0.35"))


settings = Settings()
