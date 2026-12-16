import os
from urllib.parse import quote, urlunsplit

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):


    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # groq
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GROQ_API_KEY: str | None = None

    # embeddings + reranker
    JINA_API_KEY:str

    # vector database
    QDRANT_URL:str = Field(validation_alias=AliasChoices("QDRANT_CLUSTER_ENDPOINT", "QDRANT_URL"))
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "enterprise_rag"

    # database - langgraph checkpointer
    NEON_DB_URL:str

    #  rate limiting
    UPSTASH_REDIS_URL: str
    UPSTASH_REDIS_REST_TOKEN: str

    # api safety
    API_KEY: str | None = Field(default=None, alias="RAG_API_KEY")
    RATE_LIMIT_PER_MINUTE: int = 20
    STRICT_STARTUP: bool = False

    LOGFIRE_TOKEN: str | None = None
    LOGFIRE_BASE_URL: str | None = None 

    LANGSMITH_TRACING: str = "true"
    LANGSMITH_API_KEY: str | None = None
    LANGSMITH_PROJECT: str = "enterprise_rag"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"


    @field_validator("QDRANT_API_KEY", mode="before")
    @classmethod
    def _empty_qdrant_key_as_none(cls,v):
        if v =="" or v is None:
            return None
        return v

    # @property
    # def judge_api_key(self) -> str:
    #     return self.JUDGEOPENAI_API_KEY

    @property
    def postgres_uri(self) -> str:
        base = self.NEON_DB_URL.rstrip("/")
        keepalive = "keepalives=1&keepalives_idle=30&keepalives_interval=10&keepalives_count=5"
        if "?" in base:
            return f"{base}&{keepalive}"
        return f"{base}?{keepalive}"

    @property
    def redis_url(self) -> str:
        host = self.UPSTASH_REDIS_URL.replace("https://", "").rstrip("/")
        token = quote(self.UPSTASH_REDIS_REST_TOKEN, safe="")
        netloc = f"default:{token}@{host}"
        return urlunsplit(("rediss", netloc, "/0", "ssl_cert_reqs=required", ""))


settings = Settings()


def apply_langchain_env():

    if settings.LANGSMITH_TRACING and settings.LANGSMITH_API_KEY:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.LANGSMITH_TRACING)
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.LANGSMITH_API_KEY)
    if settings.LANGSMITH_PROJECT:
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.LANGSMITH_PROJECT)
    if settings.LANGSMITH_ENDPOINT:
        os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.LANGSMITH_ENDPOINT)


apply_langchain_env()