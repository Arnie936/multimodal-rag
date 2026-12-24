
from google.genai import types
from lib.gemini_client import get_client

REASONING_MODEL = "gemini-3.5-flash-lite"


def _build_multimodal_contents(
    query: str,
    context_chunks: list[dict],
    conversation_history: str | None = None,
) -> list:
    """
    Build Gemini input containing retrieved text and actual image bytes.
    Each image remains associated with its source number.
    """

    contents = []

    if conversation_history:
        contents.append(
            f"Conversation so far:\n{conversation_history}\n\n"
        )

    contents.append("Retrieved document context:\n")

    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("original_filename", "unknown")
        content_type = chunk.get("content_type", "unknown")
        element_type = chunk.get("element_type", "unknown")
        similarity = chunk.get("similarity", 0)

        page_number = chunk.get("page_number")
        metadata = chunk.get("metadata") or {}
        text = chunk.get("text_content") or "(No text content)"

        source_description = (
            f"[Source {i}]\n"
            f"Filename: {source}\n"
            f"Content type: {content_type}\n"
            f"Element type: {element_type}\n"
            f"Similarity: {similarity:.3f}\n"
        )

        if page_number is not None:
            source_description += f"Page: {page_number}\n"
        if metadata.get("video_id") is not None:
            source_description += (
                f"Video modality: {metadata.get('modality', 'unknown')}\n"
                f"Video time: {metadata.get('start_sec')}-"
                f"{metadata.get('end_sec')} seconds\n"
            )
            if metadata.get("scene_id") is not None:
                source_description += (
                    f"Scene: {metadata['scene_id']}\n"
                )

        contents.append(source_description)
        contents.append(f"Content:\n{text}\n")

        # Attach actual retrieved media bytes.
        media_bytes = chunk.get("media_bytes")
        media_mime_type = chunk.get("media_mime_type")

        if (
            isinstance(media_bytes, bytes)
            and media_bytes
            and media_mime_type
            and media_mime_type.split("/", 1)[0]
            in ("image", "audio", "video")
        ):
            media_label = {
                "image": "Image",
                "audio": "Audio",
                "video": "Video",
            }[media_mime_type.split("/", 1)[0]]
            contents.append(
                f"[{media_label} belonging to Source {i}, "
                f"page {page_number}]:"
            )

            contents.append(
                types.Part.from_bytes(
                    data=media_bytes,
                    mime_type=media_mime_type,
                )
            )

        contents.append("\n---\n")

    contents.append(f"\nQuestion: {query}")

    return contents


def _generate_response(
    query: str,
    context_chunks: list[dict],
    system_instruction: str,
    conversation_history: str | None = None,
) -> str:

    contents = _build_multimodal_contents(
        query=query,
        context_chunks=context_chunks,
        conversation_history=conversation_history,
    )

    response = get_client().models.generate_content(
        model=REASONING_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
        ),
    )

    return response.text or ""


def reason(query: str, context_chunks: list[dict]) -> str:
    """Reason using retrieved text and image context."""

    system_instruction = (
        "You are a helpful assistant that answers questions "
        "based on the provided context, including text, images, audio and video. "
        "Analyze supplied media when it is relevant to the question. "
        "Cite your sources by referencing the source numbers [Source N]. "
        "If the context doesn't contain enough information, say so clearly. "
        "Always respond in the same language as the user's question."
    )

    return _generate_response(
        query=query,
        context_chunks=context_chunks,
        system_instruction=system_instruction,
    )


def reason_with_context(
    query: str,
    context_chunks: list[dict],
    conversation_history: str,
) -> str:
    """Reason using retrieved text, images and prior conversation."""

    system_instruction = (
        "You are a helpful assistant that answers questions "
        "based on the provided document context, including text, images, audio "
        "and video, "
        "and conversation history. "
        "Analyze supplied media when it is relevant to the question. "
        "Cite your sources by referencing the source numbers [Source N]. "
        "If the context doesn't contain enough information, say so clearly. "
        "Always respond in the same language as the user's question."
        "Do not generate Markdown image links or HTML image tags. "
        "Describe images in text; the application displays retrieved images separately. "
    )

    return _generate_response(
        query=query,
        context_chunks=context_chunks,
        system_instruction=system_instruction,
        conversation_history=conversation_history,
    )
