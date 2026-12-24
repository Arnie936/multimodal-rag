import unittest
from unittest.mock import MagicMock, patch

from lib import video_describer


class VideoDescriberTests(unittest.TestCase):
    @patch("lib.video_describer.types.Part.from_bytes")
    @patch("lib.video_describer.get_client")
    def test_summarizes_video_as_visible_actions(
        self,
        get_client,
        from_bytes,
    ):
        response = MagicMock(text="  A person opens a cabinet.  ")
        get_client.return_value.models.generate_content.return_value = response
        from_bytes.return_value = "video part"

        summary = video_describer.summarize_video_scene(b"video bytes")

        self.assertEqual(summary, "A person opens a cabinet.")
        call = get_client.return_value.models.generate_content.call_args
        self.assertEqual(
            call.kwargs["model"],
            video_describer.VIDEO_DESCRIPTION_MODEL,
        )
        self.assertIn("Do not transcribe", call.kwargs["contents"][0])
        from_bytes.assert_called_once_with(
            data=b"video bytes",
            mime_type="video/mp4",
        )

    def test_rejects_empty_video(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            video_describer.summarize_video_scene(b"")

    @patch("lib.video_describer.get_client")
    def test_rejects_empty_model_summary(self, get_client):
        get_client.return_value.models.generate_content.return_value.text = None

        with self.assertRaisesRegex(RuntimeError, "empty video scene summary"):
            video_describer.summarize_video_scene(b"video bytes")


if __name__ == "__main__":
    unittest.main()
