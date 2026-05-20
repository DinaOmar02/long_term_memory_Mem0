import dspy
from pydantic import BaseModel
from datetime import datetime

from GenerateEmbeddings import generate_embeddings
from VectorDB import (
    EmbeddedMemory,
    RetrievedMemory,
    delete_records,
    insert_memories,
    search_memories,
)
from models import LLMModelEnum
from helpers.config import get_settings

settings = get_settings()



class MemoryWithIds(BaseModel):
    memory_id: int
    memory_text: str
    memory_categories: list[str]


class UpdateMemorySignature(dspy.Signature):
    """
    You will be given the conversation between user and assistant and some
    similar memories from the database. Your goal is to decide how to combine
    the new memories into the database with the existing memories.

    Actions meaning:
    - ADD: add new memories into the database as a new memory
    - UPDATE: update an existing memory with richer information.
    - DELETE: remove memory items from the database that aren't required
              anymore due to new information
    - NOOP: No need to take any action

    If no action is required you can finish.
    Think less and do actions.
    """

    messages: list[dict] = dspy.InputField()
    existing_memories: list[MemoryWithIds] = dspy.InputField()
    summary: str = dspy.OutputField(
        description="Summarize what you did. Very short (less than 10 words)"
    )


async def update_memories_agent(
    user_id: int,
    messages: list[dict],
    existing_memories: list[RetrievedMemory],
):
    def get_point_id_from_memory_id(memory_id: int) -> str:
        return existing_memories[memory_id].point_id

    async def add_memory(memory_text: str, categories: list[str]) -> str:
        """Add a new memory into the database."""
        print("Adding memory:", memory_text)
        print("Categories:", categories)

        embeddings = await generate_embeddings([memory_text])
        await insert_memories(
            memories=[
                EmbeddedMemory(
                    user_id=user_id,
                    memory_text=memory_text,
                    categories=categories,
                    date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                    embedding=embeddings[0],
                )
            ]
        )
        return f"Memory: '{memory_text}' was added to DB"

    async def update(
        memory_id: int, updated_memory_text: str, categories: list[str]
    ) -> str:
        """
        Update memory_id to use updated_memory_text.

        Args:
            memory_id: integer index of the memory to replace
            updated_memory_text: simple atomic factoid replacing the old memory
            categories: use existing categories or create new ones if required
        """
        print(
            "Memory updating:"
            f"\n  Original: {existing_memories[memory_id].memory_text}"
            f"\n  New:      {updated_memory_text}"
        )

        point_id = get_point_id_from_memory_id(memory_id)
        await delete_records([point_id])

        embeddings = await generate_embeddings([updated_memory_text])
        await insert_memories(
            memories=[
                EmbeddedMemory(
                    user_id=user_id,
                    memory_text=updated_memory_text,
                    categories=categories,
                    date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                    embedding=embeddings[0],
                )
            ]
        )
        return f"Memory {memory_id} has been updated to: '{updated_memory_text}'"

    async def noop() -> str:
        """Call this if no action is required."""
        return "No action done"

    async def delete(memory_ids: list[int]) -> str:
        """Remove these memory_ids from the database."""
        print("Deleting memories:")
        for memory_id in memory_ids:
            print(" -", existing_memories[memory_id].memory_text)

        point_ids = [get_point_id_from_memory_id(mid) for mid in memory_ids]
        await delete_records(point_ids)
        return f"Memories {memory_ids} deleted"

    memory_ids = [
        MemoryWithIds(
            memory_id=idx,
            memory_text=m.memory_text,
            memory_categories=m.categories,
        )
        for idx, m in enumerate(existing_memories)
    ]

    memory_updater = dspy.ReAct(
        UpdateMemorySignature,
        tools=[add_memory, update, delete, noop],
        max_iters=3,
    )

    with dspy.context(
        lm=dspy.LM(
            model=LLMModelEnum.GEMINI_FLASH.value,
            api_key=settings.GEMINI_API_KEY,
            temperature=1,
            max_tokens=16000,
        )
    ):
        out = await memory_updater.acall(
            messages=messages, existing_memories=memory_ids
        )

    return out.summary



async def update_memories(user_id: int, messages: list[dict]) -> str:
    latest_user_message = [
        x["content"] for x in messages if x["role"] == "user"
    ][-1]

    embedding = (await generate_embeddings([latest_user_message]))[0]
    retrieved_memories = await search_memories(
        search_vector=embedding, user_id=user_id
    )

    response = await update_memories_agent(
        user_id=user_id,
        existing_memories=retrieved_memories,
        messages=messages,
    )
    return response



async def _test():
    from VectorDB import create_memory_collection
    await create_memory_collection()

    messages = [{"role": "user", "content": "I want to go to Tokyo"}]
    response = await update_memories(user_id=1, messages=messages)
    print(response)


if __name__ == "__main__":
    import asyncio, sys

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(_test())