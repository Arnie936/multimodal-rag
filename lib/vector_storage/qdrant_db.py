
import os
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

COLLECTION_NAME = "multimodal_documents"
VECTOR_SIZE = 3072

_client = None


def get_client() -> QdrantClient:
    global _client

    if _client is None:
        url = os.getenv("QDRANT_URL")
        api_key = os.getenv("QDRANT_API_KEY")

        if not url or not api_key:
            raise RuntimeError(
                "QDRANT_URL or QDRANT_API_KEY missing in .env"
            )

        _client = QdrantClient(
            url=url,
            api_key=api_key,
        )

    return _client

def create_payload_indexes():
    client = get_client()

    fields = [
        "collection",
        "content_type",
        "source_file_id",
        "element_type",
        "original_filename",
    ]

    for field in fields:
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )

    print("Qdrant payload indexes created.")

def create_collection():
    client = get_client()

    if client.collection_exists(COLLECTION_NAME):
        print(f"Collection already exists: {COLLECTION_NAME}")
    else:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )
        print(f"Collection created successfully: {COLLECTION_NAME}")

    create_payload_indexes()

    return client.get_collection(COLLECTION_NAME)

def generate_point_id(
    source_file_id: str | None,
    original_filename: str,
    collection: str,
    element_type: str | None,
    chunk_index: int,
) -> str:
    # Stable ID prevents duplicate points during re-ingestion.
    identity = (
        f"{collection}|{source_file_id or original_filename}|"
        f"{element_type or 'default'}|{chunk_index}"
    )

    return str(uuid5(NAMESPACE_URL, identity))


def insert_document(
    title: str,
    content_type: str,
    original_filename: str,
    chunk_index: int,
    chunk_total: int,
    text_content: str | None,
    metadata: dict,
    embedding: list[float],
    file_data: str | None = None,
    collection: str = "default",
    source_file_id: str | None = None,
    element_type: str | None = None,
    page_number: int | None = None,
    bbox: dict | None = None,
    storage_path: str | None = None,
) -> dict:

    if len(embedding) != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE} dimensions, "
            f"received {len(embedding)}"
        )

    point_id = generate_point_id(
        source_file_id,
        original_filename,
        collection,
        element_type,
        chunk_index,
    )

    payload = {
        "title": title,
        "content_type": content_type,
        "original_filename": original_filename,
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "text_content": (
            text_content.replace("\x00", "")
            if text_content else text_content
        ),
        "metadata": metadata or {},
        "file_data": file_data,
        "collection": collection,
        "source_file_id": source_file_id,
        "element_type": element_type,
        "page_number": page_number,
        "bbox": bbox,
        "storage_path": storage_path,
    }

    get_client().upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload,
            )
        ],
        wait=True,
    )

    return {
        "id": point_id,
        **payload,
    }


def search_documents(
    query_embedding: list[float],
    match_threshold: float = 0.5,
    match_count: int = 10,
    filter_type: str | None = None,
    filter_collection: str | None = None,
) -> list[dict]:

    conditions = []

    if filter_type:
        conditions.append(
            models.FieldCondition(
                key="content_type",
                match=models.MatchValue(value=filter_type),
            )
        )

    if filter_collection:
        conditions.append(
            models.FieldCondition(
                key="collection",
                match=models.MatchValue(value=filter_collection),
            )
        )

    query_filter = (
        models.Filter(must=conditions)
        if conditions else None
    )

    response = get_client().query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=query_filter,
        limit=match_count,
        score_threshold=match_threshold,
        with_payload=True,
    )

    results = []

    for point in response.points:
        row = dict(point.payload or {})
        row["id"] = str(point.id)
        row["score"] = point.score
        results.append(row)

    return results


def get_existing_elements_for_source(
    source_file_id: str,
) -> set[tuple[str | None, int]]:

    client = get_client()

    scroll_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="source_file_id",
                match=models.MatchValue(value=source_file_id),
            )
        ]
    )

    existing = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=scroll_filter,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            existing.add((
                payload.get("element_type"),
                payload.get("chunk_index"),
            ))

        if offset is None:
            break

    return existing

def get_existing_chunks_for_source(source_file_id: str):
    client = get_client()

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source_file_id",
                    match=models.MatchValue(value=source_file_id),
                )
            ]
        ),
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "id": str(point.id),
            **(point.payload or {}),
        }
        for point in points
    ]


def get_existing_chunks(original_filename: str):
    client = get_client()

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="original_filename",
                    match=models.MatchValue(value=original_filename),
                )
            ]
        ),
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "id": str(point.id),
            **(point.payload or {}),
        }
        for point in points
    ]


def get_all_documents(limit: int = 1000):
    client = get_client()

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "id": str(point.id),
            **(point.payload or {}),
        }
        for point in points
    ]


def get_collections():
    documents = get_all_documents()

    return sorted({
        item["collection"]
        for item in documents
        if item.get("collection")
    })

def delete_document(doc_id: str):
    client = get_client()

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.PointIdsList(
            points=[doc_id]
        ),
        wait=True,
    )


def delete_by_filename(original_filename: str):
    client = get_client()

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="original_filename",
                        match=models.MatchValue(value=original_filename),
                    )
                ]
            )
        ),
        wait=True,
    )


def delete_by_source_file(source_file_id: str):
    client = get_client()

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_file_id",
                        match=models.MatchValue(value=source_file_id),
                    )
                ]
            )
        ),
        wait=True,
    )

def get_stats():
    client = get_client()

    info = client.get_collection(COLLECTION_NAME)

    documents = get_all_documents()

    content_types = {}
    collections = {}

    for doc in documents:
        content_type = doc.get("content_type", "unknown")
        collection = doc.get("collection", "default")

        content_types[content_type] = (
            content_types.get(content_type, 0) + 1
        )

        collections[collection] = (
            collections.get(collection, 0) + 1
        )

    return {
        "total_documents": info.points_count or 0,
        "total_vectors": info.indexed_vectors_count or 0,
        "content_types": content_types,
        "collections": collections,
    }


def export_collection(collection: str):
    client = get_client()

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="collection",
                    match=models.MatchValue(value=collection),
                )
            ]
        ),
        limit=1000,
        with_payload=True,
        with_vectors=True,
    )

    return [
        {
            "id": str(point.id),
            "payload": point.payload,
            "vector": point.vector,
        }
        for point in points
    ]


def import_documents(rows: list[dict]):
    client = get_client()

    points = []

    for row in rows:
        points.append(
            models.PointStruct(
                id=row["id"],
                vector=row["vector"],
                payload=row["payload"],
            )
        )

    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

    return len(points)