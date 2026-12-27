from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    APP_NAME: str = "Smart Gate Automation API"
    DATABASE_URL: str = "postgresql+psycopg://smartgate:smartgate@db:5432/smartgate"
    JWT_SECRET: str = "dev-secret-change-in-production-smart-gate-2026"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    # Email 2FA settings
    TWO_FACTOR_ENABLED: bool = True
    TWO_FACTOR_EXPIRE_MINUTES: int = 10
    TWO_FACTOR_MAX_ATTEMPTS: int = 5
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM_EMAIL: str = ""
    SMTP_USE_TLS: bool = True
    SMTP_USE_SSL: bool = False

    # Optional API key for the external CV / Raspberry Pi service
    CV_API_KEY: str = ""
    CV_SERVICE_URL: str = "http://cv-service:8001"
    CV_SERVICE_TIMEOUT_SECONDS: float = 30.0

    # GPS geofence ML trigger (home gate coordinates used for feature engineering)
    HOME_LAT: float = 43.238949
    HOME_LON: float = 76.889709
    GPS_API_KEY: str = ""

    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000,http://localhost"

    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")


settings = Settings()
