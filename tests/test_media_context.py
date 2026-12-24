import unittest
from unittest.mock import patch

from google.genai import types

from lib import db, reasoning


class MediaContextTests(unittest.TestCase):
    @patch("lib.chunker.render_pdf_page", return_value=b"page preview")
    @patch("lib.db.download_file", return_value=b"source PDF")
    def test_attaches_the_exact_pdf_page_as_a_preview(
        self,
        download,
        render_page,
    ):
        rows = [{
            "content_type": "pdf",
            "element_type": "pdf_page",
            "page_number": 4,
            "source_file_id": "source-1",
            "storage_path": "collection/original/report.pdf",
        }]

        result = db.attach_media_to_results(rows)

        self.assertEqual(result[0]["media_bytes"], b"page preview")
        self.assertEqual(result[0]["media_mime_type"], "image/png")
        download.assert_called_once_with("collection/original/report.pdf")
        render_page.assert_called_once_with(b"source PDF", 4)

    @patch("lib.db.download_file")
    def test_attaches_audio_and_video_bytes_with_mime_types(self, download):
        download.side_effect = [b"audio bytes", b"video bytes"]
        rows = [
            {
                "content_type": "audio",
                "storage_path": "collection/audio.mp3",
                "metadata": {"mime_type": "audio/mpeg"},
            },
            {
                "content_type": "video",
                "storage_path": "collection/video.mp4",
                "metadata": {"mime_type": "video/mp4"},
            },
        ]

        result = db.attach_media_to_results(rows)

        self.assertEqual(result[0]["media_bytes"], b"audio bytes")
        self.assertEqual(result[0]["media_mime_type"], "audio/mpeg")
        self.assertEqual(result[1]["media_bytes"], b"video bytes")
        self.assertEqual(result[1]["media_mime_type"], "video/mp4")

    def test_reasoning_context_includes_audio_and_video_parts(self):
        contents = reasoning._build_multimodal_contents(
            query="Describe the recording",
            context_chunks=[
                {
                    "original_filename": "recording.mp3",
                    "content_type": "audio",
                    "media_bytes": b"audio bytes",
                    "media_mime_type": "audio/mpeg",
                },
                {
                    "original_filename": "clip.mp4",
                    "content_type": "video",
                    "media_bytes": b"video bytes",
                    "media_mime_type": "video/mp4",
                },
            ],
        )

        media_parts = [
            item for item in contents if isinstance(item, types.Part)
        ]
        self.assertEqual(
            [part.inline_data.mime_type for part in media_parts],
            ["audio/mpeg", "video/mp4"],
        )


if __name__ == "__main__":
    unittest.main()
