from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from lib import chunker


class VideoChunkingTests(unittest.TestCase):
    def test_extracted_video_scene_preserves_optional_audio(self):
        def extract_scene(command, **kwargs):
            Path(command[-1]).write_bytes(b"scene with optional audio")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with (
            patch(
                "lib.chunker.imageio_ffmpeg.get_ffmpeg_exe",
                return_value="ffmpeg",
            ),
            patch(
                "lib.chunker.subprocess.run",
                side_effect=extract_scene,
            ) as run_ffmpeg,
        ):
            scene_bytes = chunker.extract_video_scene(
                b"source video",
                start_sec=0.0,
                end_sec=2.0,
            )

        command = run_ffmpeg.call_args.args[0]
        self.assertIn("0:a:0?", command)
        self.assertNotIn("-an", command)
        self.assertEqual(command[command.index("-c:a") + 1], "aac")
        self.assertEqual(scene_bytes, b"scene with optional audio")

    def test_video_segments_include_audio_and_original_timestamps(self):
        def segment_video(command, **kwargs):
            output_pattern = command[-1]
            Path(output_pattern % 0).write_bytes(b"first segment")
            Path(output_pattern % 1).write_bytes(b"last segment")
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="",
                stderr=(
                    "Duration: 00:00:15.25, start: 0.000000\n"
                    "Stream #0:1: Audio: aac"
                ),
            )

        with (
            patch(
                "lib.chunker.imageio_ffmpeg.get_ffmpeg_exe",
                return_value="ffmpeg",
            ),
            patch(
                "lib.chunker.subprocess.run",
                side_effect=segment_video,
            ) as run_ffmpeg,
        ):
            segments = chunker.chunk_video_segments(
                b"source video",
                max_seconds=10,
            )

        self.assertEqual(
            [
                (segment["start_sec"], segment["end_sec"])
                for segment in segments
            ],
            [(0.0, 10.0), (10.0, 15.25)],
        )
        self.assertTrue(all(segment["has_audio"] for segment in segments))
        self.assertIn("0:a:0?", run_ffmpeg.call_args.args[0])

    def test_detects_and_numbers_video_scenes(self):
        video = MagicMock()
        manager = MagicMock()
        manager.get_scene_list.return_value = [
            (
                SimpleNamespace(get_seconds=lambda: 0.0),
                SimpleNamespace(get_seconds=lambda: 2.5),
            ),
            (
                SimpleNamespace(get_seconds=lambda: 2.5),
                SimpleNamespace(get_seconds=lambda: 5.0),
            ),
        ]
        scene_detect = ModuleType("scenedetect")
        scene_detect.ContentDetector = MagicMock()
        scene_detect.SceneManager = MagicMock(return_value=manager)
        scene_detect.open_video = MagicMock(return_value=video)

        with patch.dict(sys.modules, {"scenedetect": scene_detect}):
            scenes = chunker.detect_video_scenes(b"video")

        self.assertEqual(
            scenes,
            [
                {"scene_id": 1, "start": 0.0, "end": 2.5},
                {"scene_id": 2, "start": 2.5, "end": 5.0},
            ],
        )
        video.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
