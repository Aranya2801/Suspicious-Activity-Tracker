import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///./sat.db"))
    jwt_secret: str = field(default_factory=lambda: _env("JWT_SECRET_KEY", ""))
    token_minutes: int = field(default_factory=lambda: int(_env("ACCESS_TOKEN_EXPIRE_MINUTES", "60")))
    data_dir: Path = field(default_factory=lambda: Path(_env("SAT_DATA_DIR", "./data")))
    anomaly_threshold: float = field(default_factory=lambda: float(_env("ANOMALY_THRESHOLD", "0.99")))

    def __post_init__(self):
        if not self.jwt_secret:
            # refuse to start with a guessable secret instead of silently using one
            raise RuntimeError("JWT_SECRET_KEY is not set (see .env.example)")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "videos").mkdir(exist_ok=True)
        (self.data_dir / "models").mkdir(exist_ok=True)


_settings = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
