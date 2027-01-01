from pydantic_settings import BaseSettings
from pydantic import ConfigDict

class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env")

    OPENAI_API_KEY: str
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    COLLECTION_NAME: str = "music_docs"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    EMBEDDING_MODEL: str = "openai"

settings = Settings()