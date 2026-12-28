"""All settings in one place. Each one can be changed with an environment variable."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Example: LAYOUT_MIN_SCORE=0.6 keeps only boxes with a score of 0.6 or more."""

    model_config = SettingsConfigDict(env_prefix="LAYOUT_", env_file=".env")

    # Pydantic reserves names that start with "model_", so this is "weights".
    weights: Path = Path("models/heron.onnx")
    min_score: float = Field(default=0.5, gt=0, le=1)

    max_file_mb: int = Field(default=20, gt=0)
    max_pages: int = Field(default=20, gt=0)
    max_megapixels: int = Field(default=50, gt=0)

    # How long a request waits when another document is being analysed.
    max_wait_seconds: float = Field(default=20, ge=0)

    frontend: Path = Path("frontend/dist")
