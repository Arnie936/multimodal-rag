import io
import unittest
from unittest.mock import call, patch

from PIL import Image

from lib import embedder
from lib.embedding_models import EMBEDDINGGEMMA


class EmbedBatchTests(unittest.TestCase):
    @patch("lib.embedder._embed_with_retry")
    def test_returns_one_embedding_per_input_in_order(self, embed_with_retry):
        embed_with_retry.side_effect = [[1.0], [2.0], [3.0]]

        result = embedder.embed_batch(
            ["first", "second", "third"],
            task_type="RETRIEVAL_QUERY",
        )

        self.assertEqual(result, [[1.0], [2.0], [3.0]])
        self.assertEqual(
            embed_with_retry.call_args_list,
            [
                call("first", "RETRIEVAL_QUERY"),
                call("second", "RETRIEVAL_QUERY"),
                call("third", "RETRIEVAL_QUERY"),
            ],
        )

    @patch("lib.embedder._embed_with_retry")
    def test_empty_input_returns_no_embeddings(self, embed_with_retry):
        self.assertEqual(embedder.embed_batch([]), [])
        embed_with_retry.assert_not_called()


class GeminiVideoTests(unittest.TestCase):
    @patch("lib.embedder._gemini_part_embedding", return_value=[0.1] * 3072)
    @patch("lib.embedder.types.Part.from_bytes")
    @patch("lib.chunker.extract_video_frames")
    def test_sends_video_bytes_directly_to_gemini(
        self,
        extract_frames,
        from_bytes,
        embed_part,
    ):
        part = object()
        from_bytes.return_value = part

        vector = embedder.embed_video(
            b"video payload",
            mime_type="video/mp4",
            task_type="RETRIEVAL_QUERY",
        )

        from_bytes.assert_called_once_with(
            data=b"video payload",
            mime_type="video/mp4",
        )
        embed_part.assert_called_once_with(part, "RETRIEVAL_QUERY")
        extract_frames.assert_not_called()
        self.assertEqual(len(vector), 3072)


class EmbeddingGemmaVideoTests(unittest.TestCase):
    @patch("lib.embedder._embeddinggemma_encode", return_value=[0.1] * 768)
    @patch("lib.chunker.extract_video_frames")
    def test_decodes_video_with_pip_ffmpeg_and_passes_frames(
        self,
        extract_frames,
        encode,
    ):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2), color="black").save(buffer, format="PNG")
        extract_frames.return_value = [{
            "image_bytes": buffer.getvalue(),
            "timestamp": 0,
            "mime_type": "image/png",
        }]

        vector = embedder.embed_video(
            b"synthetic video",
            mime_type="video/mp4",
            embedding_model=EMBEDDINGGEMMA,
        )

        extract_frames.assert_called_once_with(
            b"synthetic video",
            suffix=".mp4",
            interval_seconds=1,
        )
        self.assertEqual(len(vector), 768)
        encoded_input = encode.call_args.args[0]
        self.assertIsInstance(encoded_input["image"], Image.Image)
        self.assertEqual(encoded_input["image"].size, (2, 2))


if __name__ == "__main__":
    unittest.main()
