from __future__ import annotations
import io
from pathlib import Path
import subprocess
import tempfile
import os
import re
import fitz  # PyMuPDF
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (DocumentConverter,PdfFormatOption,)
from docling_core.types.doc import PictureItem, TableItem
import imageio_ffmpeg
from scenedetect import ContentDetector, SceneManager, open_video

def extract_pdf_with_docling(pdf_bytes: bytes) -> dict:
    """
    Extract structured PDF content using Docling.

    Returns:
        {
            "page_count": int,
            "pages": [
                {
                    "page_number": int,
                    "markdown": str
                }
            ],
            "elements": [
                {
                    "element_type": str,
                    "page_number": int | None,
                    "bbox": dict | None,
                    "image_bytes": bytes | None
                }
            ]
        }
    """

   

    # Docling accepts a file path. Use a temporary PDF for uploaded bytes.
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf",
    ) as temp_file:
        temp_file.write(pdf_bytes)
        temp_path = temp_file.name

    try:
        pipeline_options = PdfPipelineOptions(
            generate_picture_images=True,
            use_embedded_picture_images=True,
        )

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

        conversion_result = converter.convert(temp_path)
        document = conversion_result.document

        # Extract Markdown separately for each page.
        pages = []

        for page_no in sorted(document.pages.keys()):
            pages.append({
                "page_number": page_no,
                "markdown": document.export_to_markdown(
                    page_no=page_no
                ),
            })

        # Extract picture and table images.
        elements = []

        for item, _level in document.iterate_items():

            if not isinstance(item, (PictureItem, TableItem)):
                continue

            image = item.get_image(document)

            if image is None:
                continue

            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")

            provenance = item.prov[0] if item.prov else None

            bbox = None
            page_number = None

            if provenance:
                page_number = provenance.page_no

                box = provenance.bbox

                bbox = {
                    "left": box.l,
                    "top": box.t,
                    "right": box.r,
                    "bottom": box.b,
                    "coordinate_origin": str(box.coord_origin),
                }

            elements.append({
                "element_type": (
                    "table"
                    if isinstance(item, TableItem)
                    else "picture"
                ),
                "page_number": page_number,
                "bbox": bbox,
                "image_bytes": image_buffer.getvalue(),
            })

        return {
            "page_count": len(document.pages),
            "pages": pages,
            "elements": elements,
        }

    finally:
        os.unlink(temp_path)

def chunk_text(text: str, max_tokens: int = 6000, overlap: int = 500) -> list[str]:
    """Split text into chunks by approximate token count (1 token ~ 4 chars)."""
    max_chars = max_tokens * 4
    overlap_chars = overlap * 4
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap_chars
    return chunks


def chunk_pdf(pdf_bytes: bytes, max_pages: int = 5) -> list[bytes]:
    """Split a PDF into sub-PDFs of at most max_pages pages. Returns list of PDF bytes."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as src:
        total = len(src)
        if total <= max_pages:
            return [pdf_bytes]
        chunks = []
        for start in range(0, total, max_pages):
            end = min(start + max_pages, total)
            with fitz.open() as dst:
                dst.insert_pdf(src, from_page=start, to_page=end - 1)
                chunks.append(dst.tobytes())
        return chunks


def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract all text and page count from a PDF."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
        return text, len(doc)


def render_pdf_page(pdf_bytes: bytes, page_number: int) -> bytes:
    """Render a one-based PDF page number to PNG bytes."""
    if page_number < 1:
        raise ValueError("page_number must be 1 or greater.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        if page_number > len(doc):
            raise ValueError(
                f"page_number {page_number} exceeds the PDF page count."
            )
        page = doc.load_page(page_number - 1)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        return pixmap.tobytes("png")


def load_audio_segment(audio_bytes: bytes, fmt: str):
    """Decode audio with the bundled FFmpeg binary, without requiring ffprobe."""
    from pydub import AudioSegment

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    AudioSegment.converter = ffmpeg
    decoded_wav = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            fmt,
            "-i",
            "pipe:0",
            "-vn",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout
    return AudioSegment.from_file(
        io.BytesIO(decoded_wav),
        format="wav",
    )


def audio_to_wav(audio_bytes: bytes, fmt: str) -> tuple[bytes, float]:
    segment = load_audio_segment(audio_bytes, fmt)
    output = io.BytesIO()
    segment.export(output, format="wav")
    return output.getvalue(), len(segment) / 1000.0


def chunk_audio(audio_bytes: bytes, fmt: str = "mp3", max_seconds: int = 75) -> list[bytes]:
    """Split audio into segments of max_seconds. Returns list of audio bytes."""
    seg = load_audio_segment(audio_bytes, fmt)
    duration_ms = len(seg)
    max_ms = max_seconds * 1000
    if duration_ms <= max_ms:
        return [audio_bytes]
    chunks = []
    for start_ms in range(0, duration_ms, max_ms):
        end_ms = min(start_ms + max_ms, duration_ms)
        part = seg[start_ms:end_ms]
        buf = io.BytesIO()
        part.export(buf, format=fmt)
        chunks.append(buf.getvalue())
    return chunks


def detect_video_scenes(
    video_bytes: bytes,
    suffix: str = ".mp4",
) -> list[dict]:

    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = Path(temp_dir) / f"input{suffix}"
        video_path.write_bytes(video_bytes)

        video = open_video(str(video_path))
        try:
            scene_manager = SceneManager()
            scene_manager.add_detector(ContentDetector())
            scene_manager.detect_scenes(video=video)
            scene_list = scene_manager.get_scene_list()
            if not scene_list:
                duration = video.duration.get_seconds()
                if duration <= 0:
                    raise RuntimeError(
                        "PySceneDetect did not find any video scenes."
                    )
                return [{
                    "scene_id": 1,
                    "start": 0.0,
                    "end": float(duration),
                }]

            scenes = []
            for scene_id, (start, end) in enumerate(scene_list, start=1):
                start_sec = float(start.get_seconds())
                end_sec = float(end.get_seconds())
                if start_sec < 0 or end_sec <= start_sec:
                    raise RuntimeError(
                        "PySceneDetect returned invalid scene timestamps."
                    )
                scenes.append({
                    "scene_id": scene_id,
                    "start": start_sec,
                    "end": end_sec,
                })
            return scenes
        finally:
            video.close()


def extract_video_scene(
    video_bytes: bytes,
    start_sec: float,
    end_sec: float,
    suffix: str = ".mp4",
) -> bytes:
    if start_sec < 0 or end_sec <= start_sec:
        raise ValueError("A scene must have a positive time range.")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        input_path = temp_path / f"input{suffix}"
        output_path = temp_path / "scene.mp4"
        input_path.write_bytes(video_bytes)

        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-y",
                "-i",
                str(input_path),
                "-ss",
                str(start_sec),
                "-t",
                str(end_sec - start_sec),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Video scene extraction failed:\n" + result.stderr
            )

        scene_bytes = output_path.read_bytes()
        if not scene_bytes:
            raise RuntimeError("FFmpeg extracted an empty video scene.")
        return scene_bytes


def chunk_video_segments(
    video_bytes: bytes,
    suffix: str = ".mp4",
    max_seconds: int = 120,
) -> list[dict]:
    if max_seconds <= 0:
        raise ValueError("max_seconds must be greater than zero.")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    chunks = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        input_path = temp_path / f"input{suffix}"
        output_pattern = str(temp_path / "chunk_%03d.mp4")

        input_path.write_bytes(video_bytes)

        command = [
            ffmpeg,
            "-hide_banner",
            "-y",
            "-i", str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-force_key_frames",
            f"expr:gte(t,n_forced*{max_seconds})",
            "-f", "segment",
            "-segment_time", str(max_seconds),
            "-reset_timestamps", "1",
            output_pattern,
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "Video chunking failed:\n" + result.stderr
            )

        duration_match = re.search(
            r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
            result.stderr,
        )
        if not duration_match:
            raise RuntimeError(
                "FFmpeg did not report the source video duration."
            )
        duration_seconds = (
            int(duration_match.group(1)) * 3600
            + int(duration_match.group(2)) * 60
            + float(duration_match.group(3))
        )
        has_audio = bool(
            re.search(r"Stream #\d+:\d+.*Audio:", result.stderr)
        )

        chunk_files = sorted(
            temp_path.glob("chunk_*.mp4")
        )

        for index, chunk_file in enumerate(chunk_files):
            chunk_bytes = chunk_file.read_bytes()

            if chunk_bytes:
                start_sec = index * max_seconds
                end_sec = min(start_sec + max_seconds, duration_seconds)
                if end_sec <= start_sec:
                    raise RuntimeError(
                        "FFmpeg produced a video segment outside the "
                        "reported source duration."
                    )
                chunks.append({
                    "video_bytes": chunk_bytes,
                    "start_sec": float(start_sec),
                    "end_sec": float(end_sec),
                    "has_audio": has_audio,
                })

    if not chunks:
        raise RuntimeError(
            "FFmpeg did not generate any video chunks."
        )

    return chunks


def chunk_video(
    video_bytes: bytes,
    suffix: str = ".mp4",
    max_seconds: int = 120,
) -> list[bytes]:
    return [
        segment["video_bytes"]
        for segment in chunk_video_segments(
            video_bytes,
            suffix=suffix,
            max_seconds=max_seconds,
        )
    ]


def extract_audio_from_video(
    video_bytes: bytes,
    suffix: str = ".mp4",
) -> bytes:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = Path(temp_dir) / f"input{suffix}"
        video_path.write_bytes(video_bytes)

        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-map",
                "0:a:0?",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )

        if result.returncode != 0:
            error = result.stderr.decode(errors="replace")
            if (
                "does not contain any stream" in error
                or "matches no streams" in error
            ):
                return b""
            raise RuntimeError(
                "Video audio extraction failed:\n"
                + error
            )
        if not result.stdout:
            return b""

        return result.stdout


def extract_video_frames(
    video_bytes: bytes,
    suffix: str = ".mp4",
    interval_seconds: int = 5,
) -> list[dict]:

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    frames = []

    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, f"input{suffix}")
        output_pattern = os.path.join(temp_dir, "frame_%06d.jpg")

        with open(video_path, "wb") as f:
            f.write(video_bytes)

        command = [
            ffmpeg,
            "-i", video_path,
            "-vf", f"fps=1/{interval_seconds}",
            "-q:v", "2",
            output_pattern,
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "FFmpeg frame extraction failed:\n"
                f"{result.stderr}"
            )

        frame_files = sorted(Path(temp_dir).glob("frame_*.jpg"))

        for index, frame_path in enumerate(frame_files):
            frames.append({
                "timestamp": index * interval_seconds,
                "image_bytes": frame_path.read_bytes(),
                "mime_type": "image/jpeg",
            })

    return frames