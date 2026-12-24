import os
import re
import mimetypes
from uuid import uuid5, NAMESPACE_URL
from supabase import create_client, Client

from lib.embedding_models import (
    EMBEDDINGGEMMA,
    GEMINI,
    MODEL_DIMENSIONS,
)
from lib.storage.local_storage import (
    upload_file as local_upload_file,
    download_file as local_download_file,
    delete_file as local_delete_file,
    file_exists as local_file_exists,
)

_client: Client | None = None


# ---------------------------------------------------------------------
# Supabase PostgreSQL: source-file metadata only
# ---------------------------------------------------------------------

def get_client() -> Client:
    global _client

    if _client is None:
        supabase_url = os.environ.get("SUPABASE_URL")
        service_key = os.environ.get("SUPABASE_SERVICE_KEY")

        if not supabase_url or not service_key:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set."
            )

        _client = create_client(supabase_url, service_key)

    return _client


def create_source_file(
    title: str,
    original_filename: str,
    mime_type: str,
    collection: str,
    storage_path: str,
    sha256: str,
    size_bytes: int,
) -> dict:
    """Create or retrieve the parent metadata record for an uploaded file."""

    row = {
        "title": title,
        "original_filename": original_filename,
        "mime_type": mime_type,
        "collection": collection,
        "storage_path": storage_path,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "processing_status": "uploaded",
    }

    result = (
        get_client()
        .table("source_files")
        .upsert(row, on_conflict="collection,sha256")
        .execute()
    )

    if not result.data:
        raise RuntimeError("Could not create source file record.")

    return result.data[0]


def update_source_file_status(
    source_file_id: str,
    status: str,
) -> None:
    """Update the ingestion status of a source file in Supabase."""

    (
        get_client()
        .table("source_files")
        .update({"processing_status": status})
        .eq("id", source_file_id)
        .execute()
    )


# ---------------------------------------------------------------------
# Local storage: original files and extracted media
# ---------------------------------------------------------------------

def upload_file(data: bytes, path: str, mime_type: str) -> str:
    """Save a file locally and return its relative storage path."""
    return local_upload_file(data, path, mime_type)


def download_file(path: str) -> bytes:
    """Read a file from local storage."""
    return local_download_file(path)


def delete_file(path: str) -> None:
    """Delete a file from local storage."""
    local_delete_file(path)


def file_exists(path: str) -> bool:
    """Check whether a local storage file exists."""
    return local_file_exists(path)


def get_file_url(path: str) -> str:
    """Local files do not have public URLs."""
    raise NotImplementedError(
        "Local storage files do not have public URLs. "
        "Use download_file(path) and display the returned bytes."
    )


# ---------------------------------------------------------------------
# Supabase: document chunks, embeddings, search and management
# ---------------------------------------------------------------------

DOCUMENT_TABLES = {
    GEMINI: "documents",
    EMBEDDINGGEMMA: "documents_gemma",
}


def _documents_table(embedding_model: str) -> str:
    try:
        return DOCUMENT_TABLES[embedding_model]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported embedding model: {embedding_model}"
        ) from exc


def _generate_document_id(
    source_file_id: str | None,
    original_filename: str,
    collection: str,
    element_type: str | None,
    chunk_index: int,
) -> str:
    identity = (
        f"{collection}|{source_file_id or original_filename}|"
        f"{element_type or 'default'}|{chunk_index}"
    )
    return str(uuid5(NAMESPACE_URL, identity))


def _fetch_all(table: str, columns: str = "*") -> list[dict]:
    """Fetch all rows in bounded pages (Supabase/PostgREST default limit)."""
    rows = []
    page_size = 1000
    offset = 0

    while True:
        response = (
            get_client()
            .table(table)
            .select(columns)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size

    return rows


def _fetch_equal(
    table: str,
    column: str,
    value: str,
    columns: str = "*",
) -> list[dict]:
    rows = []
    page_size = 1000
    offset = 0

    while True:
        response = (
            get_client()
            .table(table)
            .select(columns)
            .eq(column, value)
            .range(offset, offset + page_size - 1)
            .execute()
        )
        page = response.data or []
        rows.extend(page)
        if len(page) < page_size:
            break
        offset += page_size

    return rows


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
    embedding_model: str = GEMINI,
) -> dict:
    """Insert a document chunk into the selected model's vector index."""
    expected_size = MODEL_DIMENSIONS.get(embedding_model)
    if expected_size is None:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")
    if len(embedding) != expected_size:
        raise ValueError(
            f"Expected {expected_size} dimensions for {embedding_model}, "
            f"received {len(embedding)}"
        )

    doc_id = _generate_document_id(
        source_file_id,
        original_filename,
        collection,
        element_type,
        chunk_index,
    )

    row = {
        "id": doc_id,
        "title": title,
        "content_type": content_type,
        "original_filename": original_filename,
        "chunk_index": chunk_index,
        "chunk_total": chunk_total,
        "text_content": (
            text_content.replace("\x00", "") if text_content else text_content
        ),
        "metadata": metadata or {},
        "embedding": embedding,
        "file_data": file_data,
        "collection": collection,
        "source_file_id": source_file_id,
        "element_type": element_type,
        "page_number": page_number,
        "bbox": bbox,
        "storage_path": storage_path,
    }

    response = (
        get_client()
        .table(_documents_table(embedding_model))
        .upsert(row, on_conflict="id")
        .execute()
    )

    if not response.data:
        return row
    return response.data[0]


def update_document_metadata(
    source_file_id: str,
    content_type: str,
    chunk_index: int,
    metadata: dict,
    text_content: str | None = None,
    element_type: str | None = None,
    embedding_model: str = GEMINI,
) -> None:
    update = {"metadata": metadata or {}}
    if text_content is not None:
        update["text_content"] = text_content

    query = (
        get_client()
        .table(_documents_table(embedding_model))
        .update(update)
        .eq("source_file_id", source_file_id)
        .eq("content_type", content_type)
        .eq("chunk_index", chunk_index)
    )
    if element_type is not None:
        query = query.eq("element_type", element_type)
    query.execute()


def search_documents(
    query_embedding: list[float],
    match_threshold: float = 0.5,
    match_count: int = 10,
    filter_type: str | None = None,
    filter_collection: str | None = None,
    embedding_model: str = GEMINI,
) -> list[dict]:
    """Run vector search against the selected model's Supabase index."""
    rpc_name = (
        "match_documents_gemma"
        if embedding_model == EMBEDDINGGEMMA
        else "match_documents"
    )
    if embedding_model not in DOCUMENT_TABLES:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")

    response = (
        get_client()
        .rpc(
            rpc_name,
            {
                "query_embedding": query_embedding,
                "match_threshold": match_threshold,
                "match_count": match_count,
                "filter_type": filter_type,
                "filter_collection": filter_collection,
            },
        )
        .execute()
    )

    results = response.data or []
    for row in results:
        row["score"] = float(row.get("similarity", 0.0))
    return results


def hybrid_search(
    query_text: str,
    query_embedding: list[float],
    match_threshold: float = 0.3,
    match_count: int = 10,
    filter_type: str | None = None,
    filter_collection: str | None = None,
    vector_weight: float = 0.7,
    text_weight: float = 0.3,
    embedding_model: str = GEMINI,
) -> list[dict]:
    """Use the selected model's Supabase hybrid-search RPC."""
    if embedding_model not in DOCUMENT_TABLES:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")
    rpc_name = (
        "hybrid_search_gemma"
        if embedding_model == EMBEDDINGGEMMA
        else "hybrid_search"
    )
    try:
        response = (
            get_client()
            .rpc(
                rpc_name,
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
            )
            .execute()
        )
        results = response.data or []
        for row in results:
            row["score"] = float(row.get("similarity", 0.0))
            row["vector_score"] = float(row.get("similarity", 0.0))
        return results
    except Exception:
        pass

    candidate_count = max(match_count * 5, match_count)
    candidates = search_documents(
        query_embedding=query_embedding,
        match_threshold=match_threshold,
        match_count=candidate_count,
        filter_type=filter_type,
        filter_collection=filter_collection,
        embedding_model=embedding_model,
    )

    query_terms = {
        token.lower()
        for token in re.findall(r"\w+", query_text)
        if len(token) > 1
    }

    if not query_terms:
        return candidates[:match_count]

    total_weight = vector_weight + text_weight
    if total_weight <= 0:
        raise ValueError("vector_weight + text_weight must be greater than zero.")

    ranked = []

    for item in candidates:
        content = item.get("text_content") or ""
        content_terms = {
            token.lower()
            for token in re.findall(r"\w+", content)
            if len(token) > 1
        }

        lexical_score = (
            len(query_terms & content_terms) / len(query_terms)
            if query_terms
            else 0.0
        )

        vector_score = float(item.get("score", 0.0))
        combined_score = (
            vector_weight * vector_score + text_weight * lexical_score
        ) / total_weight

        result = dict(item)
        result["vector_score"] = vector_score
        result["text_score"] = lexical_score
        result["hybrid_score"] = combined_score
        ranked.append(result)

    ranked.sort(key=lambda row: row["hybrid_score"], reverse=True)
    return ranked[:match_count]


def get_existing_elements_for_source(
    source_file_id: str,
    embedding_model: str = GEMINI,
) -> set[tuple[str | None, int]]:
    """Return existing element indexes from the selected model's index."""
    rows = _fetch_equal(
        _documents_table(embedding_model),
        "source_file_id",
        source_file_id,
        "element_type,chunk_index",
    )
    return {
        (row.get("element_type"), row.get("chunk_index"))
        for row in rows
        if row.get("chunk_index") is not None
    }


def get_existing_video_summaries_for_source(
    source_file_id: str,
    embedding_model: str = GEMINI,
) -> set[int]:
    """Return scene indexes that already have a generated text summary."""
    rows = _fetch_equal(
        _documents_table(embedding_model),
        "source_file_id",
        source_file_id,
        "element_type,chunk_index,text_content",
    )
    return {
        row["chunk_index"]
        for row in rows
        if (
            row.get("element_type") == "video_scene"
            and row.get("chunk_index") is not None
            and row.get("text_content")
        )
    }


def get_existing_chunks_for_source(
    source_file_id: str,
    embedding_model: str = GEMINI,
) -> set[int]:
    """Return chunk indexes already stored for this source file."""
    rows = _fetch_equal(
        _documents_table(embedding_model),
        "source_file_id",
        source_file_id,
        "chunk_index",
    )

    return {
        row["chunk_index"]
        for row in rows
        if row.get("chunk_index") is not None
    }


def get_existing_chunks(
    original_filename: str,
    embedding_model: str = GEMINI,
) -> set[int]:
    """Return chunk indexes already stored for this filename."""
    rows = _fetch_equal(
        _documents_table(embedding_model),
        "original_filename",
        original_filename,
        "chunk_index",
    )

    return {
        row["chunk_index"]
        for row in rows
        if row.get("chunk_index") is not None
    }


def get_all_documents(embedding_model: str = GEMINI) -> list[dict]:
    """Return chunks indexed by the selected embedding model."""
    return _fetch_all(_documents_table(embedding_model))


def get_collections(embedding_model: str = GEMINI) -> list[str]:
    """Return collection names present in the selected model's index."""
    rows = _fetch_all(_documents_table(embedding_model), "collection")
    return sorted({
        row["collection"] for row in rows if row.get("collection")
    })


def delete_document(doc_id: str) -> None:
    """Delete a document chunk from every model-specific index."""
    for table in DOCUMENT_TABLES.values():
        get_client().table(table).delete().eq("id", doc_id).execute()


def delete_by_filename(original_filename: str) -> int:
    """Delete matching chunks from every model index; return unique count."""
    existing_ids = set()
    for table in DOCUMENT_TABLES.values():
        existing_ids.update(
            row["id"]
            for row in _fetch_equal(
                table,
                "original_filename",
                original_filename,
                "id",
            )
        )
        get_client().table(table).delete().eq(
            "original_filename", original_filename
        ).execute()
    return len(existing_ids)


def delete_by_source_file(source_file_id: str) -> None:
    """Delete source-file chunks from every model-specific index."""
    for table in DOCUMENT_TABLES.values():
        get_client().table(table).delete().eq(
            "source_file_id", source_file_id
        ).execute()


def delete_elements_for_source(
    source_file_id: str,
    element_type: str,
    embedding_model: str = GEMINI,
) -> None:
    """Delete one element type from a source in the selected model index."""
    (
        get_client()
        .table(_documents_table(embedding_model))
        .delete()
        .eq("source_file_id", source_file_id)
        .eq("element_type", element_type)
        .execute()
    )


def get_stats(embedding_model: str = GEMINI) -> dict:
    """Return counts for the selected model's index."""
    documents = get_all_documents(embedding_model)
    by_type = {}
    collections = {}
    for document in documents:
        content_type = document.get("content_type", "unknown")
        collection = document.get("collection", "default")
        by_type[content_type] = by_type.get(content_type, 0) + 1
        collections[collection] = collections.get(collection, 0) + 1

    return {
        "total": len(documents),
        "by_type": by_type,
        "total_vectors": len(documents),
        "collections": collections,
    }


def get_companion_pdf_images(
    results: list[dict],
    embedding_model: str = GEMINI,
) -> list[dict]:
    """Return visual chunks from matched pages in the selected model index."""
    matched_pages = {}

    for row in results:
        if (
            row.get("content_type") != "pdf"
            or row.get("element_type") != "pdf_text"
            or row.get("source_file_id") is None
            or row.get("page_number") is None
        ):
            continue

        key = (row["source_file_id"], row["page_number"])
        current = matched_pages.get(key)
        if current is None or float(row.get("similarity", 0.0)) > float(
            current.get("similarity", 0.0)
        ):
            matched_pages[key] = row

    if not matched_pages:
        return []

    source_ids = list({source_id for source_id, _ in matched_pages})
    page_numbers = list({page_number for _, page_number in matched_pages})

    response = (
        get_client()
        .table(_documents_table(embedding_model))
        .select(
            "id,title,content_type,original_filename,chunk_index,"
            "chunk_total,text_content,metadata,file_data,collection,"
            "source_file_id,element_type,page_number,bbox,storage_path,"
            "created_at"
        )
        .in_("source_file_id", source_ids)
        .in_("page_number", page_numbers)
        .in_("element_type", ["pdf_picture", "pdf_table_image"])
        .execute()
    )

    existing_ids = {row.get("id") for row in results}
    companions = []

    for image in response.data or []:
        key = (image.get("source_file_id"), image.get("page_number"))
        if key not in matched_pages or image.get("id") in existing_ids:
            continue

        parent = matched_pages[key]
        score = float(parent.get("similarity", parent.get("score", 0.0)))
        image["similarity"] = score
        image["score"] = score
        image["retrieval_method"] = "matched_page"
        companions.append(image)

    return companions


# ---------------------------------------------------------------------
# Media retrieval: attach local image bytes to Supabase search results
# ---------------------------------------------------------------------

def attach_media_to_results(results: list[dict]) -> list[dict]:
    def _is_pdf_page(row: dict) -> bool:
        return (
            row.get("content_type") == "pdf"
            and row.get("page_number") is not None
            and row.get("element_type") not in (
                "pdf_picture",
                "pdf_table_image",
            )
        )

    pdf_source_paths = {}
    missing_pdf_paths = [
        row
        for row in results
        if _is_pdf_page(row)
        and not row.get("storage_path")
        and row.get("source_file_id")
    ]
    if missing_pdf_paths:
        source_ids = list({row["source_file_id"] for row in missing_pdf_paths})
        response = (
            get_client()
            .table("source_files")
            .select("id,storage_path")
            .in_("id", source_ids)
            .execute()
        )
        pdf_source_paths = {
            row["id"]: row["storage_path"]
            for row in response.data or []
        }

    pdf_bytes_by_path = {}

    for row in results:
        element_type = row.get("element_type")
        content_type = row.get("content_type")

        is_pdf_page = _is_pdf_page(row)
        is_pdf_image = element_type in (
            "pdf_picture",
            "pdf_table_image",
        )
        is_stored_media = content_type in ("image", "audio", "video")

        if not (is_pdf_page or is_pdf_image or is_stored_media):
            continue

        storage_path = row.get("storage_path")
        if is_pdf_page and not storage_path:
            storage_path = pdf_source_paths.get(row.get("source_file_id"))
        if not storage_path:
            row["media_bytes"] = None
            row["media_mime_type"] = None
            continue

        try:
            if is_pdf_page:
                if storage_path not in pdf_bytes_by_path:
                    pdf_bytes_by_path[storage_path] = download_file(
                        storage_path
                    )
                from lib.chunker import render_pdf_page

                row["media_bytes"] = render_pdf_page(
                    pdf_bytes_by_path[storage_path],
                    row["page_number"],
                )
                row["media_mime_type"] = "image/png"
                continue

            row["media_bytes"] = download_file(storage_path)
            metadata = row.get("metadata") or {}
            mime_type = metadata.get("mime_type")
            if not mime_type:
                mime_type = mimetypes.guess_type(storage_path)[0]
            if not mime_type:
                mime_type = {
                    "image": "image/png",
                    "audio": "audio/mpeg",
                    "video": "video/mp4",
                }.get(content_type)
            row["media_mime_type"] = mime_type
        except Exception as exc:
            print("MEDIA DOWNLOAD ERROR:", repr(exc))
            row["media_bytes"] = None
            row["media_mime_type"] = None

    return results


# ---------------------------------------------------------------------
# Supabase export/import
# ---------------------------------------------------------------------

def export_collection(
    collection: str,
    embedding_model: str = GEMINI,
) -> list[dict]:
    """Export rows from the selected model's index."""
    response = (
        get_client()
        .table(_documents_table(embedding_model))
        .select("*")
        .eq("collection", collection)
        .execute()
    )

    exported = []
    for row in response.data or []:
        payload = dict(row)
        vector = payload.pop("embedding", None)
        payload.pop("created_at", None)
        exported.append({
            "id": row["id"],
            "payload": payload,
            "vector": vector,
        })
    return exported


def import_documents(
    rows: list[dict],
    embedding_model: str = GEMINI,
) -> int:
    """Import rows into the selected model's index."""
    expected_size = MODEL_DIMENSIONS.get(embedding_model)
    if expected_size is None:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")

    imported = []
    for row in rows:
        payload = dict(row.get("payload") or {})
        payload["id"] = row.get("id") or payload.get("id")
        payload["embedding"] = row.get("vector")
        payload.pop("created_at", None)
        vector = payload.get("embedding")
        if vector is not None and len(vector) != expected_size:
            raise ValueError(
                f"Expected {expected_size} dimensions for {embedding_model}, "
                f"received {len(vector)}"
            )
        if payload["id"] and vector is not None:
            imported.append(payload)

    if imported:
        get_client().table(_documents_table(embedding_model)).upsert(
            imported,
            on_conflict="id",
        ).execute()
    return len(imported)
