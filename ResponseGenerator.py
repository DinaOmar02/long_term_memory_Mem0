import asyncio
import warnings

import dspy
from rich.console import Console
from rich.rule import Rule

warnings.filterwarnings("ignore")

from GenerateEmbeddings import generate_embeddings
from UpdateMemory import update_memories
from VectorDB import get_all_categories, search_memories, stringify_retrieved_point
from models import LLMModelEnum
from helpers.config import get_settings

settings = get_settings()
console = Console(log_path=False)


model = dspy.LM(
    model=LLMModelEnum.GEMINI_FLASH.value,
    api_key=settings.GEMINI_API_KEY,
    temperature=1,
    max_tokens=16000,
)


class ResponseGenerator(dspy.Signature):
    """
    You will be given a past conversation transcript between user and an AI
    agent, plus the latest question by the user.

    You have the option to look up past memories from a vector database to
    fetch relevant context if required. If you can't find the answer from the
    transcript or your own knowledge, use the provided search tool calls.

    You are also provided a list of existing categories in the memory database
    to quickly search across categories. Select multiple categories as a list,
    or keep it empty to search the entire database.

    The retrieved information may or may not contain what the user wants.
    React accordingly.

    You must output the final response and decide whether the latest
    interaction needs to be recorded into the memory database. New memories
    are meant to store new information that the USER provides — not info
    about the AI or assistant.

    If retrieved records already contain the new information, do not save a
    duplicate. Only save if the new info is richer than what was retrieved.
    """

    transcript: list[dict] = dspy.InputField()
    existing_categories: list[str] = dspy.InputField()
    question: str = dspy.InputField()
    response: str = dspy.OutputField()
    save_memory: bool = dspy.OutputField(
        description="True if a new memory record needs to be created for the latest interaction"
    )



async def run_chat(user_id: int):

    async def fetch_similar_memories(search_text: str, categories: list[str]):
        """
        Search memories from the vector database when the conversation needs
        additional context.

        Args:
            search_text: The string to embed and use for vector similarity search.
            categories: List of strings taken from existing_categories.
                        Use an empty list ([]) to search across all categories.
        """
        console.log("Search text:", search_text)
        console.log("Categories:", categories)

        search_vector = (await generate_embeddings([search_text]))[0]
        memories = await search_memories(
            search_vector=search_vector,
            user_id=user_id,
            categories=None if len(categories) == 0 else categories,
        )
        memories_str = [stringify_retrieved_point(m) for m in memories]
        console.log("Retrieved memories:\n", "\n- ".join(memories_str))
        return {"memories": memories_str}

    response_generator = dspy.ReAct(
        ResponseGenerator, tools=[fetch_similar_memories], max_iters=2
    )

    past_messages: list[dict] = []
    existing_categories = await get_all_categories(user_id=user_id)

    console.print("Let's begin to chat!", style="bold green")

    while True:
        question = console.input("[bold cyan]> [/bold cyan]")
        console.print(Rule(style="grey50"))

        with console.status("[bold green] Working..."):

            with dspy.context(lm=model):
                out = await response_generator.acall(
                    transcript=past_messages,
                    question=question,
                    existing_categories=existing_categories,
                )

            response = out.response

            past_messages.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": response},
                ]
            )

            if out.save_memory:
                console.log("Trying to update memory...")
                update_result = await update_memories(
                    user_id=user_id,
                    messages=past_messages[-6:],
                )
                console.log(update_result, style="italic")

                existing_categories = await get_all_categories(user_id=user_id)

        console.print(f"\nAI: {response}\n\n", style="bold green")



if __name__ == "__main__":
    import sys

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(run_chat(user_id=1))