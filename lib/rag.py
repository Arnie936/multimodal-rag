from __future__ import annotations
import base64
import hashlib
import re
from pathlib import Path

from lib import (
    audio_describer,
    chunker,
    db,
    embedder,
    pdf_describer,
    reasoning,
    transcriber,
    video_describer,
)

from lib.embedding_models import EMBEDDINGGEMMA, GEMINI

MIME_MAP = {
    "image/png": "image",
    "image/jpeg": "image",
    "image/jpg": "image",
    "image/webp": "image",
    "image/gif": "image",
    "application/pdf": "pdf",
    "audio/mpeg": "audio",
    "audio/mp3": "audio",
    "audio/wav": "audio",
    "audio/x-wav": "audio",
    "video/mp4": "video",
    "video/quicktime": "video",
    "video/x-msvideo": "video",
}

AUDIO_FMT = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}

VIDEO_SUFFIX = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-msvideo": ".avi",
}

AUDIO_CHUNK_SECONDS = 75


def detect_content_type(mime: str, filename: str) -> str:
    if mime in MIME_MAP:
        return MIME_MAP[mime]
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext in ("txt", "md"):
        return "text"
    if ext in ("png", "jpg", "jpeg", "webp", "gif"):
        return "image"
    if ext == "pdf":
        return "pdf"
    if ext in ("mp3", "wav", "ogg"):
        return "audio"
    if ext in ("mp4", "mov", "avi"):
        return "video"
    return "text"


def _chunk_text_with_sections(
    text: str,
    current_section_title: str | None = None,
) -> tuple[list[tuple[str, str | None]], str | None]:
    chunks = chunker.chunk_text(text)
    headings = list(re.finditer(
        r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$",
        text,
    ))
    heading_index = 0
    search_from = 0
    chunks_with_sections = []

    for chunk in chunks:
        chunk_start = text.find(chunk, search_from)
        if chunk_start < 0:
            chunk_start = text.find(chunk)
        if chunk_start < 0:
            chunk_start = search_from

        while (
            heading_index < len(headings)
            and headings[heading_index].start() <= chunk_start
        ):
            current_section_title = headings[heading_index].group(1).strip()
            heading_index += 1

        chunks_with_sections.append((chunk, current_section_title))
        search_from = chunk_start + 1

    return chunks_with_sections, current_section_title


def _chunk_metadata(
    doc_id: str,
    page_number: int | None,
    element_type: str | None,
    section_title: str | None,
    extra: dict | None = None,
) -> dict:
    metadata = {
        "doc_id": doc_id,
        "page_number": page_number,
        "element_type": element_type,
        "section_title": section_title,
    }
    if extra:
        metadata.update(extra)
    return metadata


def _offset_transcript(
    segments: list[dict],
    offset_sec: float,
) -> list[dict]:
    return [
        {
            "speaker": segment["speaker"],
            "start": segment["start"] + offset_sec,
            "end": segment["end"] + offset_sec,
            "text": segment["text"],
        }
        for segment in segments
    ]


def ingest(
    file_bytes: bytes,
    filename: str,
    title: str,
    mime_type: str,
    collection: str = "default",
    on_progress=None,
    embedding_model: str = GEMINI,
) -> list[dict]:
    """Embed and store a file. Returns inserted document rows."""

    content_type = detect_content_type(mime_type, filename)
    safe_filename = Path(filename).name
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # --------------------------------------------------
    # 1. Upload original file
    # --------------------------------------------------

    original_storage_path = (
        f"{collection}/{file_hash}/original/{safe_filename}"
    )

    db.upload_file(
        file_bytes,
        original_storage_path,
        mime_type or "application/octet-stream",
    )

    # --------------------------------------------------
    # 2. Create parent source record
    # --------------------------------------------------

    source_file = db.create_source_file(
        title=title,
        original_filename=safe_filename,
        mime_type=mime_type or "application/octet-stream",
        collection=collection,
        storage_path=original_storage_path,
        sha256=file_hash,
        size_bytes=len(file_bytes),
    )

    source_file_id = source_file["id"]

    # --------------------------------------------------
    # 3. Helpers
    # --------------------------------------------------

    results = []
    BATCH_SIZE = 10

    def _progress(msg: str, current: int = 0, total: int = 1):
        if on_progress:
            on_progress(msg, current, total)

    # Existing chunk indexes for non-PDF processing.
    existing = db.get_existing_chunks_for_source(
        source_file_id,
        embedding_model=embedding_model,
    )

    # Existing element types and indexes for PDF processing.
    existing_elements = db.get_existing_elements_for_source(
        source_file_id,
        embedding_model=embedding_model,
    )
    existing_video_summaries = (
        db.get_existing_video_summaries_for_source(
            source_file_id,
            embedding_model=embedding_model,
        )
        if content_type == "video"
        else set()
    )

    try:
        db.update_source_file_status(source_file_id, "processing")

        # ==================================================
        # TEXT FILE
        # ==================================================

        if content_type == "text":

            text = file_bytes.decode("utf-8", errors="replace")
            chunks, _ = _chunk_text_with_sections(text)
            total = len(chunks)

            to_embed = [
                (i, chunk)
                for i, chunk in enumerate(chunks)
                if i not in existing
            ]

            for i in range(total):
                if i in existing:
                    _progress(
                        f"Skipping text chunk {i + 1}/{total}",
                        i + 1,
                        total,
                    )

            for batch_start in range(0, len(to_embed), BATCH_SIZE):

                batch = to_embed[
                    batch_start:batch_start + BATCH_SIZE
                ]

                _progress(
                    f"Embedding text chunks "
                    f"{batch[0][0] + 1}-{batch[-1][0] + 1}/{total}",
                    batch[-1][0] + 1,
                    total,
                )

                vectors = embedder.embed_batch(
                    [chunk_text for _, (chunk_text, _) in batch],
                    embedding_model=embedding_model,
                )

                if len(vectors) != len(batch):
                    raise RuntimeError(
                        "Embedding model returned a different number of "
                        "vectors than text chunks."
                    )

                for (i, (chunk_text, section_title)), vector in zip(
                    batch,
                    vectors,
                ):

                    row = db.insert_document(
                        title=title,
                        content_type="text",
                        original_filename=safe_filename,
                        chunk_index=i,
                        chunk_total=total,
                        text_content=chunk_text,
                        metadata=_chunk_metadata(
                            source_file_id,
                            page_number=None,
                            element_type="text",
                            section_title=section_title,
                            extra={"char_count": len(chunk_text)},
                        ),
                        embedding=vector,
                        collection=collection,
                        source_file_id=source_file_id,
                        embedding_model=embedding_model,
                    )

                    results.append(row)

        # ==================================================
        # STANDALONE IMAGE
        # ==================================================

        elif content_type == "image":

            if 0 in existing:
                _progress("Skipping image (exists)", 1, 1)

            else:
                _progress("Embedding image", 1, 1)

                vector = embedder.embed_image(
                    file_bytes,
                    mime_type=mime_type,
                    embedding_model=embedding_model,
                )

                image_ext = (
                    safe_filename.rsplit(".", 1)[-1].lower()
                    if "." in safe_filename
                    else "png"
                )

                image_storage_path = (
                    f"{collection}/{file_hash}/extracted/"
                    f"image_001.{image_ext}"
                )

                db.upload_file(
                    file_bytes,
                    image_storage_path,
                    mime_type,
                )

                row = db.insert_document(
                    title=title,
                    content_type="image",
                    original_filename=safe_filename,
                    chunk_index=0,
                    chunk_total=1,
                    text_content=None,
                    metadata=_chunk_metadata(
                        source_file_id,
                        page_number=None,
                        element_type=None,
                        section_title=None,
                        extra={
                            "mime_type": mime_type,
                            "size_bytes": len(file_bytes),
                        },
                    ),
                    embedding=vector,
                    collection=collection,
                    file_data=f"storage:{image_storage_path}",
                    source_file_id=source_file_id,
                    element_type="image",
                    storage_path=image_storage_path,
                    embedding_model=embedding_model,
                )

                results.append(row)

        # ==================================================
        # PDF - PAGE SUMMARIES
        # ==================================================

        elif content_type == "pdf":

            pdf_pages = chunker.chunk_pdf(file_bytes, max_pages=1)
            page_total = len(pdf_pages)

            for page_index, page_bytes in enumerate(pdf_pages):
                page_number = page_index + 1
                if ("pdf_page", page_index) in existing_elements:
                    _progress(
                        f"Skipping PDF page {page_number}/{page_total}",
                        page_number,
                        max(page_total, 1),
                    )
                    continue

                _progress(
                    f"Summarizing PDF page {page_number}/{page_total}",
                    page_number,
                    max(page_total, 1),
                )
                page_summary = pdf_describer.summarize_pdf_page(page_bytes)
                summary = page_summary["summary"]
                vector = embedder.embed_text(
                    summary,
                    embedding_model=embedding_model,
                )

                row = db.insert_document(
                    title=title,
                    content_type="pdf",
                    original_filename=safe_filename,
                    chunk_index=page_index,
                    chunk_total=page_total,
                    text_content=summary,
                    metadata=_chunk_metadata(
                        source_file_id,
                        page_number=page_number,
                        element_type="text",
                        section_title=page_summary["section_title"],
                    ),
                    embedding=vector,
                    collection=collection,
                    source_file_id=source_file_id,
                    element_type="pdf_page",
                    page_number=page_number,
                    storage_path=original_storage_path,
                    embedding_model=embedding_model,
                )
                results.append(row)

        # ==================================================
        # AUDIO
        # ==================================================

        elif content_type == "audio":

            fmt = AUDIO_FMT.get(mime_type, "mp3")

            audio_chunks = chunker.chunk_audio(
                file_bytes,
                fmt=fmt,
                max_seconds=AUDIO_CHUNK_SECONDS,
            )

            total = len(audio_chunks)

            for i, chunk_bytes in enumerate(audio_chunks):
                _progress(
                    f"Transcribing audio chunk {i + 1}/{total}",
                    i + 1,
                    total,
                )

                wav_bytes, chunk_duration = chunker.audio_to_wav(
                    chunk_bytes,
                    fmt,
                )
                transcript = transcriber.transcribe_audio(
                    wav_bytes,
                    mime_type="audio/wav",
                    duration_sec=chunk_duration,
                )
                chunk_start = i * AUDIO_CHUNK_SECONDS
                transcript = _offset_transcript(transcript, chunk_start)

                _progress(
                    f"Summarizing audio chunk {i + 1}/{total}",
                    i + 1,
                    total,
                )
                summary = audio_describer.summarize_audio(
                    chunk_bytes,
                    mime_type=mime_type,
                )

                audio_storage_path = (
                    f"{collection}/{file_hash}/extracted/"
                    f"audio_chunk_{i}.{fmt}"
                )
                metadata = _chunk_metadata(
                    source_file_id,
                    page_number=None,
                    element_type="audio",
                    section_title=None,
                    extra={
                        "format": fmt,
                        "chunk_seconds": AUDIO_CHUNK_SECONDS,
                        "start_sec": chunk_start,
                        "end_sec": chunk_start + chunk_duration,
                        "mime_type": mime_type,
                        "transcript": transcript,
                        "summary": summary,
                    },
                )

                if i in existing:
                    db.update_document_metadata(
                        source_file_id,
                        content_type="audio",
                        chunk_index=i,
                        metadata=metadata,
                        text_content=summary,
                        embedding_model=embedding_model,
                    )
                    continue

                _progress(
                    f"Embedding audio chunk {i + 1}/{total}",
                    i + 1,
                    total,
                )

                vector = embedder.embed_audio(
                    chunk_bytes,
                    mime_type=mime_type,
                    embedding_model=embedding_model,
                )

                db.upload_file(
                    chunk_bytes,
                    audio_storage_path,
                    mime_type,
                )

                row = db.insert_document(
                    title=title,
                    content_type="audio",
                    original_filename=safe_filename,
                    chunk_index=i,
                    chunk_total=total,
                    text_content=summary,
                    metadata=metadata,
                    embedding=vector,
                    collection=collection,
                    file_data=f"storage:{audio_storage_path}",
                    source_file_id=source_file_id,
                    storage_path=audio_storage_path,
                    embedding_model=embedding_model,
                )

                results.append(row)

        # ==================================================
        # VIDEO
        # ==================================================

        elif content_type == "video":

            suffix = VIDEO_SUFFIX.get(mime_type, ".mp4")

            _progress("Detecting video scenes", 0, 1)
            scenes = chunker.detect_video_scenes(
                file_bytes,
                suffix=suffix,
            )

            scene_total = len(scenes)
            for scene in scenes:
                scene_id = scene["scene_id"]
                scene_index = scene_id - 1
                scene_exists = (
                    ("video_scene", scene_index) in existing_elements
                )

                _progress(
                    f"Transcribing video scene {scene_id}/{scene_total}",
                    scene_id,
                    scene_total,
                )
                scene_bytes = chunker.extract_video_scene(
                    file_bytes,
                    start_sec=scene["start"],
                    end_sec=scene["end"],
                    suffix=suffix,
                )
                audio_bytes = chunker.extract_audio_from_video(
                    scene_bytes,
                    suffix=".mp4",
                )
                transcript = []
                if audio_bytes:
                    transcript = transcriber.transcribe_audio(
                        audio_bytes,
                        mime_type="audio/wav",
                        duration_sec=scene["end"] - scene["start"],
                    )
                    transcript = _offset_transcript(
                        transcript,
                        scene["start"],
                    )

                video_storage_path = (
                    f"{collection}/{file_hash}/extracted/"
                    f"video_scene_{scene_id}.mp4"
                )
                db.upload_file(
                    scene_bytes,
                    video_storage_path,
                    "video/mp4",
                )

                metadata = _chunk_metadata(
                    source_file_id,
                    page_number=None,
                    element_type="video_scene",
                    section_title=None,
                    extra={
                        "video_id": source_file_id,
                        "scene_id": scene_id,
                        "start_sec": scene["start"],
                        "end_sec": scene["end"],
                        "modality": "video_segment",
                        "mime_type": "video/mp4",
                        "audio_track": bool(audio_bytes),
                        "transcript": transcript,
                    },
                )

                if scene_exists:
                    summary = None
                    if scene_index not in existing_video_summaries:
                        _progress(
                            f"Summarizing visual scene {scene_id}/{scene_total}",
                            scene_id,
                            scene_total,
                        )
                        summary = video_describer.summarize_video_scene(
                            scene_bytes,
                            mime_type="video/mp4",
                        )
                        metadata["summary"] = summary
                    db.update_document_metadata(
                        source_file_id,
                        content_type="video",
                        chunk_index=scene_index,
                        metadata=metadata,
                        text_content=summary,
                        element_type="video_scene",
                        embedding_model=embedding_model,
                    )
                    continue

                _progress(
                    f"Summarizing visual scene {scene_id}/{scene_total}",
                    scene_id,
                    scene_total,
                )
                scene_summary = video_describer.summarize_video_scene(
                    scene_bytes,
                    mime_type="video/mp4",
                )
                metadata["summary"] = scene_summary
                _progress(
                    f"Embedding visual scene {scene_id}/{scene_total}",
                    scene_id,
                    scene_total,
                )
                video_vector = embedder.embed_video(
                    scene_bytes,
                    mime_type="video/mp4",
                    embedding_model=embedding_model,
                )

                row = db.insert_document(
                    title=title,
                    content_type="video",
                    original_filename=safe_filename,
                    chunk_index=scene_index,
                    chunk_total=scene_total,
                    text_content=scene_summary,
                    metadata=metadata,
                    embedding=video_vector,
                    collection=collection,
                    file_data=f"storage:{video_storage_path}",
                    source_file_id=source_file_id,
                    element_type="video_scene",
                    storage_path=video_storage_path,
                    embedding_model=embedding_model,
                )
                results.append(row)

        # --------------------------------------------------
        # 4. Mark completed only after successful ingestion
        # --------------------------------------------------

        db.update_source_file_status(
            source_file_id,
            "completed",
        )

    except Exception:

        db.update_source_file_status(
            source_file_id,
            "failed",
        )

        raise

    return results


# def query(
#     query_text: str,
#     top_k: int = 10,
#     threshold: float = 0.5,
#     filter_type: str | None = None,
#     filter_collection: str | None = None,
#     use_reasoning: bool = True,
#     use_hybrid: bool = False,
# ) -> dict:
#     """Run the full RAG pipeline: embed query -> search -> reason."""
#     query_vec = embedder.embed_query(query_text)
#     f_type = filter_type if filter_type != "all" else None
#     f_coll = filter_collection if filter_collection != "all" else None

#     if use_hybrid:
#         matches = db.hybrid_search(
#             query_text=query_text,
#             query_embedding=query_vec,
#             match_threshold=threshold,
#             match_count=top_k,
#             filter_type=f_type,
#             filter_collection=f_coll,
#         )
#     else:
#         matches = db.search_documents(
#             query_embedding=query_vec,
#             match_threshold=threshold,
#             match_count=top_k,
#             filter_type=f_type,
#             filter_collection=f_coll,
#         )
#         matches = db.attach_media_to_results(matches)

#     answer = None
#     if use_reasoning and matches:
#         print("\n--- RETRIEVED MEDIA DEBUG ---")

#         for i, row in enumerate(matches, 1):
#             media = row.get("media_bytes")

#             print(f"Source {i}")
#             print("Element:", row.get("element_type"))
#             print("Page:", row.get("page_number"))
#             print("Media attached:", media is not None)
#             print("Media size:", len(media) if media else 0)
#             print("Storage path:", row.get("storage_path"))

#         print("----------------------------\n")
#         answer = reasoning.reason(query_text, matches)
#     return {"answer": answer, "sources": matches}
def query(
    query_text: str,
    top_k: int = 10,
    threshold: float = 0.5,
    filter_type: str | None = None,
    filter_collection: str | None = None,
    use_reasoning: bool = True,
    use_hybrid: bool = False,
    embedding_model: str = GEMINI,
) -> dict:
    """Run the full RAG pipeline: embed query -> search -> reason."""

    query_vec = embedder.embed_query(
        query_text,
        embedding_model=embedding_model,
    )

    f_type = filter_type if filter_type != "all" else None
    f_coll = filter_collection if filter_collection != "all" else None

    if use_hybrid:
        matches = db.hybrid_search(
            query_text=query_text,
            query_embedding=query_vec,
            match_threshold=threshold,
            match_count=top_k,
            filter_type=f_type,
            filter_collection=f_coll,
            embedding_model=embedding_model,
        )
    else:
        matches = db.search_documents(
            query_embedding=query_vec,
            match_threshold=threshold,
            match_count=top_k,
            filter_type=f_type,
            filter_collection=f_coll,
            embedding_model=embedding_model,
        )

    matches.extend(
        db.get_companion_pdf_images(
            matches,
            embedding_model=embedding_model,
        )
    )

    # Attach locally stored media for BOTH search methods.
    matches = db.attach_media_to_results(matches)

    answer = None

    if use_reasoning and matches:
        print("\n--- RETRIEVED MEDIA DEBUG ---")

        for i, row in enumerate(matches, 1):
            media = row.get("media_bytes")

            print(f"Source {i}")
            print("Element:", row.get("element_type"))
            print("Page:", row.get("page_number"))
            print("Media attached:", media is not None)
            print("Media size:", len(media) if media else 0)
            print("Storage path:", row.get("storage_path"))

        print("----------------------------\n")

        answer = reasoning.reason(query_text, matches)

    return {
        "answer": answer,
        "sources": matches,
    }