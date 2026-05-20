from datetime import datetime
import json
import asyncio
import sys
from google import genai
from ExtractMemory import extract_and_embed_memories
from GenerateEmbeddings import generate_embeddings
from ResponseGenerator import generate_answer
from VectorDB import EmbeddedMemory, insert_memories, search_memories, stringify_retrieved_point, create_memory_collection
from helpers.config import get_settings

settings = get_settings()
user_id = 1

client = genai.Client(api_key=settings.GEMINI_API_KEY)


async def fill_up_context(messages):
    await create_memory_collection()  # creates collection if it doesn't exist, skips if it does
    infos, embeds = await extract_and_embed_memories(messages, [])

    current_date = datetime.now().strftime("%Y-%m-%d %H:%M")

    memories = [
        EmbeddedMemory(
            user_id=user_id,
            memory_text=info.information,
            categories=info.categories,
            date=current_date,
            embedding=embed
        )
        for info, embed in zip(infos, embeds)
    ]

    print(
        "\n".join(
            [f"{m.memory_text} ({m.categories})" for m in memories]
        )
    )

    await insert_memories(memories)


async def run_test_question(question):
    question_vector = (await generate_embeddings([question]))[0]

    retrieved_memories = await search_memories(
        search_vector=question_vector,  # FIX: was question_vector= which doesn't match the param name
        user_id=user_id
    )

    memory_strs = "\n- ".join(
        [stringify_retrieved_point(r) for r in retrieved_memories]
    )

    answer = await generate_answer(
        question=question,
        context=memory_strs,
        past_messages=[]
    )

    # FIX: was f"Answer": {answer} — a dict key inside an f-string, invalid syntax
    print(
        f"\n***\n"
        f"Question: {question}\n"
        f"Contexts:\n- {memory_strs}\n"
        f"Answer: {answer}\n"
        f"***\n"
    )