from contextlib import ExitStack
import unittest
from unittest.mock import patch

from lib import rag


class VideoIngestTests(unittest.TestCase):
    def test_video_ingest_stores_audio_transcript_with_visual_scene(self):
        scene = {
            "scene_id": 1,
            "start": 30.0,
            "end": 45.0,
        }
        scene_summary = "A mechanic turns the key and the engine starts."
        patches = [
            patch("lib.rag.db.upload_file"),
            patch(
                "lib.rag.db.create_source_file",
                return_value={"id": "video-parent-id"},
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
            patch("lib.rag.db.update_source_file_status"),
            patch(
                "lib.rag.db.insert_document",
                side_effect=lambda **row: row,
            ),
            patch(
                "lib.rag.chunker.detect_video_scenes",
                return_value=[scene],
            ),
            patch(
                "lib.rag.chunker.extract_video_scene",
                return_value=b"encoded visual scene",
            ),
            patch(
                "lib.rag.transcriber.transcribe_audio",
                return_value=[{
                    "speaker": "speaker_1",
                    "start": 0.5,
                    "end": 2.0,
                    "text": "The engine starts.",
                }],
            ),
            patch(
                "lib.rag.video_describer.summarize_video_scene",
                return_value=scene_summary,
            ),
            patch(
                "lib.rag.embedder.embed_video",
                return_value=[0.0] * 3072,
            ),
            patch(
                "lib.rag.embedder.embed_text",
                return_value=[0.0] * 3072,
            ),
        ]
        with ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            extract_audio = stack.enter_context(
                patch(
                    "lib.rag.chunker.extract_audio_from_video",
                    return_value=b"wav audio",
                )
            )

            rows = rag.ingest(
                b"source video",
                filename="engine.mp4",
                title="Engine",
                mime_type="video/mp4",
            )

        self.assertEqual(len(rows), 1)
        visual_row = rows[0]
        self.assertEqual(visual_row["metadata"]["modality"], "video_segment")
        self.assertEqual(visual_row["metadata"]["video_id"], "video-parent-id")

        self.assertEqual(
            (
                visual_row["metadata"]["start_sec"],
                visual_row["metadata"]["end_sec"],
            ),
            (30.0, 45.0),
        )
        self.assertEqual(
            visual_row["metadata"]["scene_id"],
            1,
        )
        self.assertEqual(
            visual_row["text_content"],
            scene_summary,
        )
        self.assertEqual(visual_row["metadata"]["summary"], scene_summary)
        self.assertTrue(visual_row["metadata"]["audio_track"])
        self.assertEqual(
            visual_row["metadata"]["transcript"],
            [{
                "speaker": "speaker_1",
                "start": 30.5,
                "end": 32.0,
                "text": "The engine starts.",
            }],
        )
        extract_audio.assert_called_once_with(
            b"encoded visual scene",
            suffix=".mp4",
        )


if __name__ == "__main__":
    unittest.main()
