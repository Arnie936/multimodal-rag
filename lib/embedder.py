import io
import os
import tempfile
import time
from functools import lru_cache

import mimetypes
import numpy as np
from google.genai import types
from google.api_core import exceptions as gax_exceptions
from lib.gemini_client import get_client
from lib.embedding_models import EMBEDDINGGEMMA, GEMINI, MODEL_DIMENSIONS

GEMINI_MODEL = "gemini-embedding-2"
EMBEDDINGGEMMA_MODEL = "google/embeddinggemma-2"
MAX_RETRIES = 3
RETRY_BASE_DELAY = 60  # seconds

_RETRYABLE = (
    gax_exceptions.ResourceExhausted,
    gax_exceptions.ServiceUnavailable,
    gax_exceptions.DeadlineExceeded,
    gax_exceptions.InternalServerError,
    ConnectionError,
)


def _normalize(vec: list[float]) -> list[float]:
    a = np.array(vec, dtype=np.float64)
    norm = np.linalg.norm(a)
    if norm > 0:
        a = a / norm
    return a.tolist()


def _embed_with_retry(contents, task_type: str) -> list[float]:
    for attempt in range(MAX_RETRIES):
        try:
            response = get_client().models.embed_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return _normalize(response.embeddings[0].values)
        except _RETRYABLE as e:
            if attempt == MAX_RETRIES - 1:
                raise
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"Embedding failed ({e}), retrying in {delay}s...")
            time.sleep(delay)


@lru_cache(maxsize=1)
def _get_embeddinggemma_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDINGGEMMA_MODEL)


def _embeddinggemma_encode(
    contents,
    prompt_name: str | None = None,
) -> list[float]:
    options = {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }
    if prompt_name:
        options["prompt_name"] = prompt_name

    vector = np.asarray(
        _get_embeddinggemma_model().encode(contents, **options)
    )
    if vector.ndim == 2:
        if vector.shape[0] != 1:
            raise RuntimeError(
                "Expected one EmbeddingGemma vector for one input."
            )
        vector = vector[0]

    expected_size = MODEL_DIMENSIONS[EMBEDDINGGEMMA]
    if vector.ndim != 1 or vector.size != expected_size:
        raise ValueError(
            f"Expected an EmbeddingGemma vector with {expected_size} "
            f"dimensions, received shape {vector.shape}."
        )
    if not np.isfinite(vector).all():
        raise ValueError("EmbeddingGemma returned a non-finite vector.")

    return vector.astype(np.float32).tolist()


def _gemini_part_embedding(part, task_type: str) -> list[float]:
    return _embed_with_retry(part, task_type)


def embed_text(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[float]:
    if embedding_model == GEMINI:
        return _embed_with_retry(text, task_type)
    if embedding_model == EMBEDDINGGEMMA:
        prompt_name = (
            "SearchQuery"
            if task_type == "RETRIEVAL_QUERY"
            else "Document"
        )
        return _embeddinggemma_encode(text, prompt_name)
    raise ValueError(f"Unsupported embedding model: {embedding_model}")


def embed_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[float]:
    if embedding_model == GEMINI:
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        return _gemini_part_embedding(part, task_type)
    if embedding_model == EMBEDDINGGEMMA:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as image:
            return _embeddinggemma_encode({
                "text": "<|image|>",
                "image": image.convert("RGB"),
            })
    raise ValueError(f"Unsupported embedding model: {embedding_model}")


def embed_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/mp3",
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[float]:
    if embedding_model == GEMINI:
        part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        return _gemini_part_embedding(part, task_type)
    if embedding_model == EMBEDDINGGEMMA:
        from lib.chunker import load_audio_segment

        audio_format = {
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
            "audio/wav": "wav",
            "audio/x-wav": "wav",
        }.get(mime_type)
        if audio_format is None:
            raise ValueError(
                f"Unsupported audio MIME type for EmbeddingGemma: "
                f"{mime_type}"
            )

        audio = load_audio_segment(
            audio_bytes,
            audio_format,
        ).set_channels(1).set_frame_rate(16000)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name
        try:
            audio.export(audio_path, format="wav")
            return _embeddinggemma_encode({
                "text": "<|audio|>",
                "audio": audio_path,
            })
        finally:
            os.unlink(audio_path)
    raise ValueError(f"Unsupported embedding model: {embedding_model}")



def embed_video(
    video_bytes: bytes,
    mime_type: str = "video/mp4",
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[float]:
    if embedding_model == GEMINI:
        part = types.Part.from_bytes(
            data=video_bytes,
            mime_type=mime_type,
        )
        return _gemini_part_embedding(part, task_type)
    if embedding_model != EMBEDDINGGEMMA:
        raise ValueError(f"Unsupported embedding model: {embedding_model}")

    from PIL import Image
    from lib.chunker import extract_video_frames

    suffix = mimetypes.guess_extension(mime_type) or ".mp4"

    frames = extract_video_frames(
        video_bytes,
        suffix=suffix,
        interval_seconds=1,
    )

    if not frames:
        raise RuntimeError("FFmpeg did not extract any frames from the video.")

    frame_embeddings = []

    for frame in frames:
        with Image.open(io.BytesIO(frame["image_bytes"])) as image:
            frame_embeddings.append(
                _embeddinggemma_encode({
                    "image": image.convert("RGB")
                })
            )

    return [
        float(value)
        for value in zip(*frame_embeddings)
        for value in [sum(value) / len(frame_embeddings)]
    ]


def embed_pdf_page_bytes(
    pdf_bytes: bytes,
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[float]:
    if embedding_model == GEMINI:
        part = types.Part.from_bytes(
            data=pdf_bytes,
            mime_type="application/pdf",
        )
        return _gemini_part_embedding(part, task_type)
    if embedding_model == EMBEDDINGGEMMA:
        raise ValueError(
            "EmbeddingGemma PDF embedding is not supported directly; "
            "embed extracted PDF text and images instead."
        )
    raise ValueError(f"Unsupported embedding model: {embedding_model}")


def embed_batch(
    contents_list: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    embedding_model: str = GEMINI,
) -> list[list[float]]:
    """Embed each text separately or use EmbeddingGemma's text batch input."""
    if embedding_model == GEMINI:
        return [
            _embed_with_retry(contents, task_type)
            for contents in contents_list
        ]
    if embedding_model == EMBEDDINGGEMMA:
        if not contents_list:
            return []
        vectors = np.asarray(
            _get_embeddinggemma_model().encode(
                contents_list,
                prompt_name=(
                    "SearchQuery"
                    if task_type == "RETRIEVAL_QUERY"
                    else "Document"
                ),
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        )
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape != (
            len(contents_list),
            MODEL_DIMENSIONS[EMBEDDINGGEMMA],
        ):
            raise ValueError(
                "EmbeddingGemma returned an unexpected batch shape: "
                f"{vectors.shape} for {len(contents_list)} inputs."
            )
        if not np.isfinite(vectors).all():
            raise ValueError("EmbeddingGemma returned non-finite vectors.")
        return vectors.astype(np.float32).tolist()
    raise ValueError(f"Unsupported embedding model: {embedding_model}")


def embed_query(
    text: str,
    embedding_model: str = GEMINI,
) -> list[float]:
    return embed_text(
        text,
        task_type="RETRIEVAL_QUERY",
        embedding_model=embedding_model,
    )
