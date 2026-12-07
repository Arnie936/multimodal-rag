import os
from supabase import create_client, Client

_client: Client | None = None


def get_client() -> Client:
    global _client
    if _client is None:
        _client = create_client(
            os.environ["SUPABASE_URL"],
            os.environ["SUPABASE_SERVICE_KEY"],
        )
    return _client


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
) -> dict:
    row = {
        "title": title,
        "content_type": content_type,
        "original_filename": original_filename,
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "text_content": text_content.replace("\x00", "") if text_content else text_content,
        "metadata": metadata,
        "embedding": embedding,
        "file_data": file_data,
        "collection": collection,
    }
    result = get_client().table("documents").insert(row).execute()
    return result.data[0]


def search_documents(
    query_embedding: list[float],
    match_threshold: float = 0.5,
    match_count: int = 10,
    filter_type: str | None = None,
    filter_collection: str | None = None,
) -> list[dict]:
    result = get_client().rpc(
        "match_documents",
        {
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
            "filter_type": filter_type,
            "filter_collection": filter_collection,
        },
    ).execute()
    return result.data


def hybrid_search(
    query_text: str,
    query_embedding: list[float],
    match_threshold: float = 0.3,
    match_count: int = 10,
    filter_type: str | None = None,
    filter_collection: str | None = None,
    vector_weight: float = 0.7,
    text_weight: float = 0.3,
) -> list[dict]:
    result = get_client().rpc(
        "hybrid_search",
        {
            "query_text": query_text,
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
            "filter_type": filter_type,
            "filter_collection": filter_collection,
            "vector_weight": vector_weight,
            "text_weight": text_weight,
        },
    ).execute()
    return result.data


def get_all_documents() -> list[dict]:
    all_rows = []
    offset = 0
    page_size = 1000
    while True:
        result = (
            get_client()
            .table("documents")
            .select("id, title, content_type, original_filename, chunk_index, chunk_total, collection, created_at")
            .order("created_at", desc=True)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        all_rows.extend(result.data)
        if len(result.data) < page_size:
            break
        offset += page_size
    return all_rows


def get_collections() -> list[str]:
    """Return sorted list of distinct collection names via RPC."""
    result = get_client().rpc("get_distinct_collections").execute()
    return [r["collection"] for r in result.data]


def get_existing_chunks(original_filename: str, collection: str = "default") -> set[int]:
    """Load chunk indices for a file, including results beyond the API row cap."""
    indices = set()
    offset = 0
    while True:
        result = (
            get_client()
            .table("documents")
            .select("chunk_index", count="exact")
            .eq("original_filename", original_filename)
            .eq("collection", collection)
            .order("chunk_index")
            .range(offset, offset + 999)
            .execute()
        )
        indices.update(row["chunk_index"] for row in result.data)
        offset += len(result.data)
        if not result.data or (result.count is not None and offset >= result.count):
            return indices


def delete_document(doc_id: str) -> None:
    get_client().table("documents").delete().eq("id", doc_id).execute()


def delete_by_filename(original_filename: str, collection: str) -> int:
    """Delete a file within one collection and return the number of deleted rows."""
    result = (
        get_client()
        .table("documents")
        .delete()
        .eq("original_filename", original_filename)
        .eq("collection", collection)
        .execute()
    )
    return len(result.data)


STORAGE_BUCKET = "rag-media"


def ensure_storage_bucket() -> None:
    """Create the storage bucket if it doesn't exist."""
    client = get_client()
    try:
        client.storage.get_bucket(STORAGE_BUCKET)
    except Exception:
        client.storage.create_bucket(
            STORAGE_BUCKET,
            options={"public": True},
        )


def upload_file(data: bytes, path: str, mime_type: str) -> str:
    """Upload binary data to storage. Returns the storage path."""
    ensure_storage_bucket()
    get_client().storage.from_(STORAGE_BUCKET).upload(
        path=path,
        file=data,
        file_options={
            "content-type": mime_type,
            "upsert": "true",
        },
    )
    return path


def get_file_url(path: str) -> str:
    """Get public URL for a storage file."""
    return (
        get_client()
        .storage.from_(STORAGE_BUCKET)
        .get_public_url(path)
    )


def download_file(path: str) -> bytes:
    """Download file bytes from storage."""
    return (
        get_client()
        .storage.from_(STORAGE_BUCKET)
        .download(path)
    )


def export_collection(collection: str) -> list[dict]:
    """Export all documents in a collection with embeddings."""
    all_rows = []
    offset = 0
    page_size = 200
    while True:
        result = (
            get_client()
            .table("documents")
            .select("*")
            .eq("collection", collection)
            .order("original_filename")
            .order("chunk_index")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        all_rows.extend(result.data)
        if len(result.data) < page_size:
            break
        offset += page_size
    return all_rows


def import_documents(rows: list[dict]) -> int:
    """Import documents from export data. Skips existing chunks."""
    imported = 0
    seen: dict[tuple[str, str], set[int]] = {}
    for row in rows:
        key = (row["original_filename"], row.get("collection", "default"))
        if key not in seen:
            seen[key] = get_existing_chunks(*key)
        index = row["chunk_index"]
        if index in seen[key]:
            continue
        # Exports include the generated search column and database defaults.
        payload = {k: v for k, v in row.items() if k not in ("id", "created_at", "fts")}
        get_client().table("documents").insert(payload).execute()
        seen[key].add(index)
        imported += 1
    return imported


def get_stats() -> dict:
    """Return total count and per-type breakdown via RPC."""
    result = get_client().rpc("get_document_stats").execute()
    by_type = {r["content_type"]: r["cnt"] for r in result.data}
    total = sum(by_type.values())
    return {"total": total, "by_type": by_type}
