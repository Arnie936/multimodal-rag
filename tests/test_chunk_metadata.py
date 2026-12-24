from contextlib import ExitStack
import unittest
from unittest.mock import patch

from lib import rag


class ChunkMetadataTests(unittest.TestCase):
    def _patch_source(self):
        patches = [
            patch("lib.rag.db.upload_file"),
            patch(
                "lib.rag.db.create_source_file",
                return_value={"id": "source-123"},
            ),
            patch(
                "lib.rag.db.get_existing_chunks_for_source",
                return_value=set(),
            ),
            patch(
                "lib.rag.db.get_existing_elements_for_source",
                return_value=set(),
            ),
            patch(
                "lib.rag.db.get_existing_video_summaries_for_source",
                return_value=set(),
            ),
            patch("lib.rag.db.delete_elements_for_source"),
            patch("lib.rag.db.update_source_file_status"),
            patch(
                "lib.rag.db.insert_document",
                side_effect=lambda **row: row,
            ),
            patch(
                "lib.rag.embedder.embed_batch",
                return_value=[[0.0] * 3072],
            ),
            patch(
                "lib.rag.chunker.detect_video_scenes",
                return_value=[{
                    "scene_id": 1,
                    "start": 0.0,
                    "end": 1.0,
                }],
            ),
            patch(
                "lib.rag.chunker.extract_video_scene",
                return_value=b"visual scene",
            ),
        ]
        return patches

    def _activate_source_patches(self, stack):
        for patcher in self._patch_source():
            stack.enter_context(patcher)

    def test_text_chunks_store_document_and_section_metadata(self):
        with ExitStack() as stack:
            self._activate_source_patches(stack)
            rows = rag.ingest(
                b"# Overview\nChunk body",
                filename="guide.md",
                title="Guide",
                mime_type="text/markdown",
            )

        self.assertEqual(len(rows), 1)
        metadata = rows[0]["metadata"]
        self.assertEqual(metadata["doc_id"], "source-123")
        self.assertIsNone(metadata["page_number"])
        self.assertEqual(metadata["element_type"], "text")
        self.assertEqual(metadata["section_title"], "Overview")

    def test_pdf_text_tables_and_pictures_store_canonical_types(self):
        extraction = {
            "pages": [{
                "page_number": 1,
                "markdown": "# Results\nPDF body",
            }],
            "elements": [
                {
                    "element_type": "table",
                    "page_number": 1,
                    "bbox": {},
                    "image_bytes": b"table image",
                },
                {
                    "element_type": "picture",
                    "page_number": 1,
                    "bbox": {},
                    "image_bytes": b"picture image",
                },
            ],
        }
        with ExitStack() as stack:
            self._activate_source_patches(stack)
            stack.enter_context(
                patch(
                    "lib.rag.chunker.extract_pdf_with_docling",
                    return_value=extraction,
                )
            )
            stack.enter_context(
                patch(
                    "lib.rag.embedder.embed_image",
                    return_value=[0.0] * 3072,
                )
            )
            rows = rag.ingest(
                b"pdf bytes",
                filename="report.pdf",
                title="Report",
                mime_type="application/pdf",
            )

        self.assertEqual(len(rows), 3)
        metadata = [row["metadata"] for row in rows]
        self.assertEqual(
            {item["element_type"] for item in metadata},
            {"text", "table", "chart"},
        )
        for item in metadata:
            self.assertEqual(item["doc_id"], "source-123")
            self.assertEqual(item["page_number"], 1)
            self.assertEqual(item["section_title"], "Results")

    def test_audio_and_video_chunks_also_store_metadata_keys(self):
        for filename, mime_type, content, chunker_target, embedder_target in (
            (
                "clip.mp3",
                "audio/mp3",
                b"audio bytes",
                "lib.rag.chunker.chunk_audio",
                "lib.rag.embedder.embed_audio",
            ),
            (
                "clip.mp4",
                "video/mp4",
                b"video bytes",
                "lib.rag.chunker.detect_video_scenes",
                "lib.rag.embedder.embed_video",
            ),
        ):
            with ExitStack() as stack:
                self._activate_source_patches(stack)
                stack.enter_context(
                    patch(
                        chunker_target,
                        return_value=[{
                            "scene_id": 1,
                            "start": 0.0,
                            "end": 1.0,
                        }] if filename.endswith(".mp4") else [b"media chunk"],
                    )
                )
                stack.enter_context(
                    patch(
                        embedder_target,
                        return_value=[0.0] * 3072,
                    )
                )
                stack.enter_context(
                    patch(
                        "lib.rag.transcriber.transcribe_audio",
                        return_value=[{
                            "speaker": None,
                            "start": 0.25,
                            "end": 0.75,
                            "text": "A person speaks.",
                        }],
                    )
                )
                if filename.endswith(".mp4"):
                    stack.enter_context(
                        patch(
                            "lib.rag.chunker.extract_audio_from_video",
                            return_value=b"wav audio",
                        )
                    )
                    stack.enter_context(
                        patch(
                            "lib.rag.video_describer.summarize_video_scene",
                            return_value="A person moves an object.",
                        )
                    )
                else:
                    stack.enter_context(
                        patch(
                            "lib.rag.chunker.audio_to_wav",
                            return_value=(b"wav audio", 1.0),
                        )
                    )
                    stack.enter_context(
                        patch(
                            "lib.rag.audio_describer.summarize_audio",
                            return_value="A person says hello.",
                        )
                    )
                rows = rag.ingest(
                    content,
                    filename=filename,
                    title="Media",
                    mime_type=mime_type,
                )

            metadata = rows[0]["metadata"]
            self.assertTrue({
                "doc_id",
                "page_number",
                "element_type",
                "section_title",
            }.issubset(metadata))
            self.assertEqual(metadata["doc_id"], "source-123")
            self.assertIsNone(metadata["page_number"])
            self.assertIsNone(metadata["section_title"])
            self.assertEqual(
                metadata["element_type"],
                "video_scene" if filename.endswith(".mp4") else "audio",
            )
            self.assertEqual(
                metadata["transcript"],
                [{
                    "speaker": None,
                    "start": 0.25,
                    "end": 0.75,
                    "text": "A person speaks.",
                }],
            )
            if filename.endswith(".mp4"):
                self.assertEqual(
                    metadata["summary"],
                    "A person moves an object.",
                )
            else:
                self.assertEqual(metadata["summary"], "A person says hello.")
                self.assertEqual(rows[0]["text_content"], "A person says hello.")


if __name__ == "__main__":
    unittest.main()
