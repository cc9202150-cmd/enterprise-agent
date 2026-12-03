"""Settings from environment variables / .env. No secret is ever hard-coded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str
    strong_model: str
    cheap_model: str
    local_base_url: str | None
    local_model: str | None
    data_dir: Path
    erp_api_url: str | None
    max_steps: int

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            strong_model=os.getenv("STRONG_MODEL", "anthropic/claude-sonnet-5.5"),
            cheap_model=os.getenv("CHEAP_MODEL", "qwen/qwen3.5-9b"),
            # optional on-prem endpoint, e.g. Ollama: http://localhost:11434/v1 with model qwen3.5:9b
            local_base_url=os.getenv("LOCAL_BASE_URL"),
            local_model=os.getenv("LOCAL_MODEL"),
            data_dir=Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))),
            # when unset, the ERP API runs in-process (ASGI); set e.g. http://localhost:8001 to call a real server
            erp_api_url=os.getenv("ERP_API_URL") or None,
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
        )

    @property
    def factory_db(self) -> Path:
        return self.data_dir / "factory.db"

    @property
    def erp_db(self) -> Path:
        return self.data_dir / "erp.db"
