"""Mobile-instant-play MP4 export normalization regressions."""
import asyncio
import copy
import subprocess
import tempfile
import unittest
from pathlib import Path

from .gallery import Gallery
from .video_export import (
    DEFAULT_VIDEO_CRF,
    align_mobile_dimensions,
    has_faststart_moov,
    is_mobile_playback_compliant,
    normalize_mp4_for_mobile,
    probe_video_streams,
    select_h264_level,
)


class _MemDB:
    def __init__(self):
        self.rows = {}

    def get(self, kind, ident):
        return copy.deepcopy(self.rows.get((kind, ident)))

    def save(self, kind, row):
        self.rows[(kind, row["id"])] = {**self.rows.get((kind, row["id"]), {}), **copy.deepcopy(row)}
        return self.get(kind, row["id"])


class VideoExportTests(unittest.IsolatedAsyncioTestCase):
    def test_dimension_alignment_and_h264_level_selection(self):
        self.assertEqual(align_mobile_dimensions(1080, 1890), (1080, 1888))
        self.assertEqual(align_mobile_dimensions(768, 1344), (768, 1344))
        self.assertEqual(align_mobile_dimensions(64, 48), (64, 48))
        self.assertEqual(select_h264_level(1080, 1888, 24.0), "4.1")
        self.assertEqual(select_h264_level(1080, 1888, 30.0), "4.1")
        self.assertEqual(select_h264_level(1080, 1888, 60.0), "4.2")

    async def test_archive_normalizes_srgb_non16_32khz_mp4_to_mobile_bt709(self):
        """Simulate ComfyUI SaveVideo output: sRGB iec61966-2-1, non-16 height (194), 32kHz AAC, long GOP, trailing moov."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_mp4 = root / "comfy_raw.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=128x194:rate=24:duration=4.5",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=4.5",
                    "-vf", "setparams=color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709:range=tv",
                    "-c:v", "libx264", "-crf", "12", "-g", "250", "-pix_fmt", "yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-colorspace", "bt709", "-color_range", "tv",
                    "-c:a", "aac", "-ar", "32000", "-b:a", "96k",
                    str(raw_mp4),
                ],
                check=True,
            )
            pre = probe_video_streams(raw_mp4)
            self.assertEqual(pre.color_transfer, "iec61966-2-1")
            self.assertEqual((pre.width, pre.height), (128, 194))
            self.assertEqual(pre.audio_sample_rate, 32000)
            self.assertFalse(has_faststart_moov(raw_mp4))
            self.assertFalse(is_mobile_playback_compliant(raw_mp4))

            gallery = Gallery(_MemDB(), None, root)

            async def _noop_upload(record):
                return record

            gallery.retry_archive = _noop_upload
            row = await gallery.archive("task-1", raw_mp4.read_bytes(), "SeedVR2_00001_.mp4", {"prompt": "test"})
            archived = Path(row["local_path"])

            # Archived file dimensions in DB match cropped 16-aligned output (194 -> 192).
            self.assertEqual((row["width"], row["height"]), (128, 192))
            post = probe_video_streams(archived)
            self.assertEqual(post.codec_name, "h264")
            self.assertEqual(post.profile, "High")
            self.assertLessEqual(post.level, 41)
            self.assertEqual(post.pix_fmt, "yuv420p")
            self.assertEqual((post.width, post.height), (128, 192))
            self.assertEqual(post.color_primaries, "bt709")
            self.assertEqual(post.color_transfer, "bt709")
            self.assertEqual(post.color_space, "bt709")
            self.assertEqual(post.color_range, "tv")
            self.assertTrue(post.has_audio)
            self.assertEqual(post.audio_codec, "aac")
            self.assertEqual(post.audio_sample_rate, 48000)
            self.assertTrue(has_faststart_moov(archived))
            self.assertTrue(is_mobile_playback_compliant(archived))

            # Second pass must be idempotent (no double re-encode).
            mtime_before = archived.stat().st_mtime_ns
            self.assertFalse(normalize_mp4_for_mobile(archived, crf=DEFAULT_VIDEO_CRF))
            self.assertEqual(archived.stat().st_mtime_ns, mtime_before)
            await asyncio.sleep(0)

    def test_concat_videos_emits_mobile_compliant_bt709_without_double_encode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_a = root / "seg_a.mp4"
            seg_b = root / "seg_b.mp4"
            for dst in (seg_a, seg_b):
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc2=size=128x194:rate=24:duration=1.5",
                        "-f", "lavfi", "-i", "sine=frequency=520:sample_rate=32000:duration=1.5",
                        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-ar", "32000",
                        str(dst),
                    ],
                    check=True,
                )
            merged = root / "merged.mp4"
            Gallery.concat_videos([seg_a, seg_b], merged, trim_overlap_frames=4, crf=DEFAULT_VIDEO_CRF)
            spec = probe_video_streams(merged)
            self.assertEqual((spec.width, spec.height), (128, 192))
            self.assertEqual(spec.color_transfer, "bt709")
            self.assertEqual(spec.audio_sample_rate, 48000)
            self.assertTrue(has_faststart_moov(merged))
            self.assertTrue(is_mobile_playback_compliant(merged))
            # Archiving concat output must not re-encode again.
            self.assertFalse(normalize_mp4_for_mobile(merged, crf=DEFAULT_VIDEO_CRF))

    def test_long_gop_bt709_is_rejected_and_normalized_to_2s_gop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clip = root / "long_gop_bt709.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=128x192:rate=24:duration=5.0",
                    "-vf", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
                    "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
                    "-crf", "20", "-g", "250", "-keyint_min", "250", "-sc_threshold", "0",
                    "-pix_fmt", "yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-movflags", "+faststart",
                    str(clip),
                ],
                check=True,
            )
            self.assertTrue(has_faststart_moov(clip))
            self.assertEqual(probe_video_streams(clip).color_transfer, "bt709")
            # Long 5s single GOP violates mobile 2s GOP ceiling.
            self.assertFalse(is_mobile_playback_compliant(clip))
            self.assertTrue(normalize_mp4_for_mobile(clip, crf=DEFAULT_VIDEO_CRF))
            self.assertTrue(is_mobile_playback_compliant(clip))
            # Second call is idempotent.
            self.assertFalse(normalize_mp4_for_mobile(clip, crf=DEFAULT_VIDEO_CRF))

    def test_non_mp4_container_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            webm = Path(tmp) / "clip.webm"
            webm.write_bytes(b"not-an-mp4")
            self.assertFalse(normalize_mp4_for_mobile(webm, crf=DEFAULT_VIDEO_CRF))


if __name__ == "__main__":
    unittest.main()
