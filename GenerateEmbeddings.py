from google import genai
from google.genai import types
from helpers.config import get_settings
from models import EmbeddingModelEnum
import asyncio
import numpy as np
import sys

settings = get_settings()

client = genai.Client(api_key=settings.GEMINI_API_KEY)


async def generate_embeddings(texts: list[str]):
    """
    Two ways to handle multiple texts for embeddings:

    1) Loop + async (used when API does NOT support batch input well)
    - We send one request per text
    - Requests run in parallel using asyncio for better performance
    - Useful when the API expects single input per call (like Gemini embed_content)

    2) Batch request (used when API supports list input directly)
    - We send all texts in a single API request
    - Simpler and usually faster (less overhead)
    - Example: OpenAI embeddings API supports this approach
    """

    # Step 1: Create embedding tasks (NOT executed yet)
    # At this stage, we are only defining the API calls,
    # but nothing is sent to Gemini yet.
    tasks = [
        client.aio.models.embed_content(
            model=EmbeddingModelEnum.GEMINI_EMBEDDING.value,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=64)
        )
        for text in texts
    ]

    # Step 2: Execute all embedding tasks concurrently
    # This is where the actual API calls happen.
    # asyncio.gather sends all requests in parallel and waits for responses.
    results = await asyncio.gather(*tasks)

    embeddings = np.stack([result.embeddings[0].values for result in results])
    print(embeddings.shape)
    return embeddings


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    texts = ["hello my name is dina", "i am an engineer"]
    asyncio.run(generate_embeddings(texts))