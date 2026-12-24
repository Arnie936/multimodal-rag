from __future__ import annotations

import json

from google.genai import types

from lib.gemini_client import get_client

PDF_DESCRIPTION_MODEL = "gemini-3.5-flash-lite"

_PDF_DESCRIPTION_PROMPT = (
    "Review this single PDF page visually. Return a concise summary of its "
    "main information, including relevant tables or charts. Also identify "
    "the page's section heading when visible. Do not reproduce the page "
    "text verbatim. Return JSON with keys section_title (string or null) "
    "and summary (string)."
)


def summarize_pdf_page(pdf_page_bytes: bytes) -> dict[str, str | None]:
    if not pdf_page_bytes:
        raise ValueError("pdf_page_bytes must not be empty.")

    response = get_client().models.generate_content(
        model=PDF_DESCRIPTION_MODEL,
        contents=[
            _PDF_DESCRIPTION_PROMPT,
            types.Part.from_bytes(
                data=pdf_page_bytes,
                mime_type="application/pdf",
            ),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "section_title": {
                        "type": "STRING",
                        "nullable": True,
                    },
                    "summary": {"type": "STRING"},
                },
                "required": ["section_title", "summary"],
            },
        ),
    )

    try:
        page_summary = json.loads(response.text or "")
        summary = page_summary["summary"].strip()
        section_title = page_summary["section_title"]
    except (AttributeError, KeyError, json.JSONDecodeError, TypeError) as exc:
        raise RuntimeError("Gemini returned an invalid PDF page summary.") from exc

    if not summary:
        raise RuntimeError("Gemini returned an empty PDF page summary.")
    if section_title is not None:
        section_title = section_title.strip() or None

    return {"summary": summary, "section_title": section_title}