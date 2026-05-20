from typing import List, Dict, Literal
import json
import asyncio
import dspy
from helpers.config import get_settings
import warnings
from pydantic import BaseModel
from GenerateEmbeddings import generate_embeddings
from models import SentimentEnum, LLMModelEnum
import sys

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
settings = get_settings()


# First phase is to Extract information from Conversation

class Memory(BaseModel):
    information: str
    categories: list[str]
    sentiment: Literal["happy", "sad", "neutral"]


# Configure LM globally at module level
dspy.configure(
    lm=dspy.LM(
        model=LLMModelEnum.GEMINI_FLASH.value,
        api_key=settings.GEMINI_API_KEY
    )
)


class MemoryExtract(dspy.Signature):
    """
    Extract relevant information from the conversation. Create memory entries
    that you should remember when speaking with the user later.

    You will be provided a list of the existing categories in the memory
    database. When predicting the category of this information, you can decide
    to create new categories, or pick from an existing one if it exists.
    """
    transcript: str = dspy.InputField()
    existing_categories: list[str] = dspy.InputField()

    no_info: bool = dspy.OutputField(description="set it true if no information to extract")
    memories: list[Memory] = dspy.OutputField()


memory_extractor = dspy.Predict(MemoryExtract)


async def extract_memories_from_messages(messages, existing_categories):
    transcript = json.dumps(messages)

    loop = asyncio.get_event_loop()
    out = await loop.run_in_executor(
        None,
        lambda: memory_extractor(transcript=transcript, existing_categories=existing_categories)
    )

    for memory in out.memories:
        print(memory.information)

    return out.memories


async def embed_memories(memories: list[Memory]):
    memory_texts = [m.information for m in memories]
    embeddings = await generate_embeddings(memory_texts)
    return embeddings


async def extract_and_embed_memories(messages, existing_categories):
    memories = await extract_memories_from_messages(messages, existing_categories)
    embeddings = await embed_memories(memories)

    return memories, embeddings


if __name__ == "__main__":

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    messages = [
        {"role": "user", "content": "I like coffee"},
        {"role": "assistant", "content": "got it!"},
        {"role": "user", "content": "actually No, I like tea more also i like to read books"},
        {"role": "user", "content": "I like chicken vey much"},
        {"role": "user", "content": "On my birthday i got a gift"}
    ]

    existing_categories = ["food_prefrences"]
    asyncio.run(extract_and_embed_memories(messages, existing_categories))