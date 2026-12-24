from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from lib import transcriber


class TranscriptionTests(unittest.TestCase):
    @patch("lib.transcriber._get_whisper_model")
    def test_returns_sentence_timestamps_and_unknown_speaker(self, get_model):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(start=0.5, end=1.75, text=" hello ")],
            SimpleNamespace(duration=2.0),
        )
        get_model.return_value = model

        segments = transcriber.transcribe_audio(
            b"audio bytes",
            mime_type="audio/wav",
            duration_sec=2.0,
        )

        self.assertEqual(
            segments,
            [{
                "start": 0.5,
                "end": 1.75,
                "speaker": None,
                "text": "hello",
            }],
        )
        self.assertEqual(
            model.transcribe.call_args.args[0].getvalue(),
            b"audio bytes",
        )
        self.assertTrue(
            model.transcribe.call_args.kwargs["vad_filter"]
        )

    @patch("lib.transcriber._get_whisper_model")
    def test_clamps_transcript_end_to_decoded_audio_duration(self, get_model):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(start=0.5, end=2.46, text=" hello ")],
            SimpleNamespace(duration=1.168),
        )
        get_model.return_value = model

        segments = transcriber.transcribe_audio(
            b"audio bytes",
            mime_type="audio/wav",
            duration_sec=1.0,
        )

        self.assertEqual(segments[0]["end"], 1.168)

    @patch("lib.transcriber._get_whisper_model")
    def test_drops_segments_starting_after_audio_ends(self, get_model):
        model = MagicMock()
        model.transcribe.return_value = (
            [SimpleNamespace(start=1.2, end=2.46, text=" hello ")],
            SimpleNamespace(duration=1.168),
        )
        get_model.return_value = model

        segments = transcriber.transcribe_audio(
            b"audio bytes",
            mime_type="audio/wav",
            duration_sec=1.0,
        )

        self.assertEqual(segments, [])


if __name__ == "__main__":
    unittest.main()
