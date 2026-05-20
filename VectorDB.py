import asyncio
from datetime import datetime
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, Filter, VectorParams, models

from helpers.config import get_settings
from models import VectorDBEnum

settings = get_settings()

client = AsyncQdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)



class EmbeddedMemory(BaseModel):
    user_id: int
    memory_text: str
    categories: list[str]
    date: str
    embedding: list[float]


class RetrievedMemory(BaseModel):
    point_id: str
    user_id: int
    memory_text: str
    categories: list[str]
    date: str
    score: float



async def create_memory_collection():
    if not await client.collection_exists(VectorDBEnum.MEMORY_COLLECTION_NAME.value):
        await client.create_collection(
            collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
            vectors_config=VectorParams(size=64, distance=Distance.DOT),
        )

        await client.create_payload_index(
            collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
            field_name="user_id",
            field_schema=models.PayloadSchemaType.INTEGER,
        )

        await client.create_payload_index(
            collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
            field_name="categories",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

        print("Collection created")
    else:
        print("Collection already exists")




async def insert_memories(memories: list[EmbeddedMemory]):
    await client.upsert(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        points=[
            models.PointStruct(
                id=uuid4().hex,
                payload={
                    "user_id": memory.user_id,
                    "categories": memory.categories,
                    "memory_text": memory.memory_text,
                    "date": memory.date,
                },
                vector=memory.embedding,
            )
            for memory in memories
        ],
    )


async def delete_records(point_ids: list[str]):
    """Delete specific points by their IDs."""
    await client.delete(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        points_selector=models.PointIdsList(points=point_ids),
    )


async def delete_user_records(user_id: int):
    """Delete ALL memory records belonging to a user."""
    await client.delete(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id", match=models.MatchValue(value=user_id)
                    )
                ]
            )
        ),
    )



async def search_memories(
    search_vector: list[float],
    user_id: int,
    categories: Optional[list[str]] = None,
) -> list[RetrievedMemory]:
    must_conditions: list[models.Condition] = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
    ]

    if categories:
        must_conditions.append(
            models.FieldCondition(
                key="categories", match=models.MatchAny(any=categories)
            )
        )

    result = await client.query_points(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        query=search_vector,
        with_payload=True,
        query_filter=Filter(must=must_conditions),
        score_threshold=0.1,
        limit=4,
    )

    return [
        convert_retrieved_records(point)
        for point in result.points
        if point is not None
    ]


async def fetch_all_user_records(user_id: int) -> list[RetrievedMemory]:
    """Fetch every memory record for a user (no vector search)."""
    result = await client.query_points(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id", match=models.MatchValue(value=user_id)
                )
            ]
        ),
    )
    return [convert_retrieved_records(point) for point in result.points]


async def get_all_categories(user_id: int) -> list[str]:
    """
    Use Qdrant's facet API to efficiently retrieve all unique category values
    for a given user.
    """
    facet_filter = Filter(
        must=[
            models.FieldCondition(
                key="user_id", match=models.MatchValue(value=user_id)
            )
        ]
    )

    facet_result = await client.facet(
        collection_name=VectorDBEnum.MEMORY_COLLECTION_NAME.value,
        key="categories",
        facet_filter=facet_filter,
        limit=1000,
    )

    return [hit.value for hit in facet_result.hits]



def convert_retrieved_records(point) -> RetrievedMemory:
    return RetrievedMemory(
        point_id=point.id,
        user_id=point.payload["user_id"],
        memory_text=point.payload["memory_text"],
        categories=point.payload["categories"],
        date=point.payload["date"],
        score=point.score,
    )


def stringify_retrieved_point(retrieved_memory: RetrievedMemory) -> str:
    return (
        f"{retrieved_memory.memory_text} "
        f"(Categories: {retrieved_memory.categories}) "
        f"Relevance: {retrieved_memory.score:.2f}"
    )



if __name__ == "__main__":
    asyncio.run(create_memory_collection())