from functools import lru_cache
from pathlib import Path
from typing import Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

RECEIVABLE_FEATURE_COLUMNS: Tuple[str, ...] = (
    "default_term_days",
    "current_balance",
    "total_debit_6m",
    "total_credit_6m",
    "payment_ratio",
    "avg_days_to_pay",
    "open_bon_count",
    "days_since_last_payment",
)

CATALOG_CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "kategori",
    "bahan_kayu",
    "finishing_warna",
)

CATALOG_BINARY_NUMERIC_COLUMNS: Tuple[str, ...] = (
    "is_ukuran_missing",
    "is_set_paket",
    "is_kristen_tanpa_korpus",
    "is_batik",
    "is_dinding",
    "is_duduk_meja",
    "panjang_nama_kata",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    grace_days: int = Field(default=7, ge=0, le=90, alias="GRACE_DAYS")
    risk_threshold_medium: float = Field(
        default=0.40, ge=0.05, le=0.90, alias="RISK_THRESHOLD_MEDIUM"
    )
    risk_threshold_high: float = Field(
        default=0.65, ge=0.10, le=0.95, alias="RISK_THRESHOLD_HIGH"
    )

    backend_api_base_url: str = Field(default="", alias="BACKEND_API_BASE_URL")
    backend_service_email: str = Field(default="", alias="BACKEND_SERVICE_EMAIL")
    backend_service_password: str = Field(default="", alias="BACKEND_SERVICE_PASSWORD")

    company_whatsapp_number: str = Field(
        default="6281200000000", alias="COMPANY_WHATSAPP_NUMBER"
    )
    company_whatsapp_label: str = Field(
        default="Admin Penjualan Maltajaya", alias="COMPANY_WHATSAPP_LABEL"
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL"
    )
    gemini_timeout_seconds: float = Field(
        default=12.0, gt=1.0, le=60.0, alias="GEMINI_TIMEOUT_SECONDS"
    )

    telegram_bot_token: str = Field(default="", alias="TELEGRAM_BOT_TOKEN")
    owner_telegram_chat_id: str = Field(default="", alias="OWNER_TELEGRAM_CHAT_ID")

    @property
    def parsed_owner_chat_id(self) -> int | None:
        raw = self.owner_telegram_chat_id.strip()
        if raw and raw.lstrip("-").isdigit():
            return int(raw)
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
