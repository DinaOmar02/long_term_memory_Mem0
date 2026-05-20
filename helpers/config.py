from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    GEMINI_API_KEY: str

    QDRANT_URL: str
    QDRANT_API_KEY: str


    class Config:
        env_file = ".env"


def get_settings():
    return Settings()



