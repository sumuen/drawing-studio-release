import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from backend.model_downloader import COLAB_WORKER_SCRIPT, DriveModelDownloader


class ModelDownloaderPatchTests(unittest.TestCase):
    def test_colab_concurrency_env_clamping(self):
        cases = [
            (None, 4),
            ('1', 1),
            ('6', 6),
            ('99', 8),
            ('0', 1),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for raw, expected in cases:
                env = {} if raw is None else {'DRAWING_COLAB_CONCURRENCY': raw}
                with patch.dict(os.environ, env, clear=False):
                    if raw is None:
                        os.environ.pop('DRAWING_COLAB_CONCURRENCY', None)
                    downloader = DriveModelDownloader(
                        db=MagicMock(),
                        drive=MagicMock(),
                        runtime_getter=lambda: None,
                        llm_runtime_getter=lambda: None,
                        data_dir=tmpdir,
                    )
                    self.assertEqual(downloader._colab_sem._value, expected)

    def test_colab_worker_sends_contiguous_bytes_and_supports_hf_range_resume(self):
        # Google Drive resumable upload rejects requests combining Content-Length with
        # generator-induced Transfer-Encoding: chunked; worker must send contiguous bytes.
        self.assertNotIn('_iter_mv', COLAB_WORKER_SCRIPT)
        self.assertIn('def put_bytes(', COLAB_WORKER_SCRIPT)
        self.assertIn('def upload_worker(', COLAB_WORKER_SCRIPT)
        self.assertIn('Range', COLAB_WORKER_SCRIPT)
        self.assertIn('shutil.disk_usage', COLAB_WORKER_SCRIPT)


if __name__ == '__main__':
    unittest.main()
