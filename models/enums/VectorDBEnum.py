#i need change this file name becuse it has many enums not vbenums only
from enum import Enum


class VectorDBEnum(Enum):
    MEMORY_COLLECTION_NAME = "memories"


class SentimentEnum(Enum):
    HAPPY = "happy"
    SAD = "sad"
    NEUTRAL = "neutral"


class EmbeddingModelEnum(Enum):
    GEMINI_EMBEDDING = "models/gemini-embedding-2-preview"


class LLMModelEnum(Enum):
    GEMINI_FLASH = "gemini/gemini-2.0-flash-lite"
    GEMINI_FLASH_2 = "gemini/gemini-2.0-flash-lite"