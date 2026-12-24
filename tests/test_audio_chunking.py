import subprocess
import unittest
from unittest.mock import patch

from pydub import AudioSegment

from lib import chunker


class AudioDecodingTests(unittest.TestCase):
    def test_uses_bundled_ffmpeg_without_ffprobe(self):
        decoded = object()
        original_converter = AudioSegment.converter

        def verify_converter(*args, **kwargs):
            self.assertEqual(
                AudioSegment.converter,
                "bundled-ffmpeg.exe",
            )
            return decoded

        with (
            patch.object(AudioSegment, "converter", original_converter),
            patch(
                "lib.chunker.imageio_ffmpeg.get_ffmpeg_exe",
                return_value="bundled-ffmpeg.exe",
            ),
            patch(
                "lib.chunker.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=b"decoded wav",
                    stderr=b"",
                ),
            ) as run_ffmpeg,
            patch(
                "pydub.AudioSegment.from_file",
                side_effect=verify_converter,
            ) as from_file,
        ):
            result = chunker.load_audio_segment(b"audio data", "mp3")

        self.assertIs(result, decoded)
        self.assertEqual(AudioSegment.converter, original_converter)
        self.assertEqual(from_file.call_args.kwargs["format"], "wav")
        self.assertEqual(
            from_file.call_args.args[0].getvalue(),
            b"decoded wav",
        )
        run_ffmpeg.assert_called_once()
        self.assertEqual(run_ffmpeg.call_args.kwargs["input"], b"audio data")
        self.assertTrue(run_ffmpeg.call_args.kwargs["check"])
        self.assertIn("bundled-ffmpeg.exe", run_ffmpeg.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
