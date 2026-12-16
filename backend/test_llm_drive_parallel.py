import hashlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.llm_runtime import LLM_PRESETS, normalize_llm_config, validate_ninfer_gpu_compatibility
from colab.llm_bootstrap import _download_from_drive, _resolve_drive_workers


def _make_fake_drive_requests(
    payload: bytes,
    *,
    support_range: bool = True,
    transient_failures_left: int = 0,
):
    stub = types.ModuleType('requests')
    state = {'range_calls': 0, 'stream_calls': 0, 'failures_left': transient_failures_left}

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b'', json_body: dict | None = None):
            self.status_code = status_code
            self.content = content
            self._json = json_body

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f'HTTP {self.status_code}')

        def iter_content(self, chunk_size: int = 1024):
            for offset in range(0, len(self.content), chunk_size):
                yield self.content[offset:offset + chunk_size]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def get(url, params=None, headers=None, stream=False, timeout=None):
        params = params or {}
        headers = headers or {}
        if params.get('fields'):
            return _FakeResp(200, json_body={'id': 'fid-1', 'name': 'model.ninfer', 'size': str(len(payload))})
        range_hdr = headers.get('Range')
        if not stream and range_hdr:
            state['range_calls'] += 1
            if state['failures_left'] > 0:
                state['failures_left'] -= 1
                return _FakeResp(503)
            if not support_range:
                return _FakeResp(200, content=payload)
            spec = range_hdr.removeprefix('bytes=')
            start_s, end_s = spec.split('-', 1)
            start = int(start_s)
            end = int(end_s) if end_s else len(payload) - 1
            return _FakeResp(206, content=payload[start:end + 1])
        state['stream_calls'] += 1
        if range_hdr and support_range:
            start = int(range_hdr.removeprefix('bytes=').split('-', 1)[0])
            return _FakeResp(206, content=payload[start:])
        return _FakeResp(200, content=payload)

    stub.get = get
    return stub, state


class LlmDriveParallelAndUnboundPresetTests(unittest.TestCase):
    def test_resolve_drive_workers_clamps_bounds(self):
        with patch.dict(os.environ, {'DRAWING_LLM_DRIVE_WORKERS': '99'}):
            self.assertEqual(_resolve_drive_workers(), 12)
        with patch.dict(os.environ, {'DRAWING_LLM_DRIVE_WORKERS': '0'}):
            self.assertEqual(_resolve_drive_workers(), 1)
        with patch.dict(os.environ, {'DRAWING_LLM_DRIVE_WORKERS': 'bad'}):
            self.assertEqual(_resolve_drive_workers(), 8)

    def test_parallel_range_download_reassembles_bytes_and_retries_transient_503(self):
        payload = os.urandom(512 * 1024 + 137)
        expected_sha = hashlib.sha256(payload).hexdigest()
        fake_req, state = _make_fake_drive_requests(payload, support_range=True, transient_failures_left=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / 'unbound.ninfer'
            with patch.dict(sys.modules, {'requests': fake_req}):
                with patch('colab.llm_bootstrap.time.sleep', return_value=None):
                    saved = _download_from_drive(
                        'fid-1',
                        'tok-xyz',
                        dest,
                        expected_sha256=expected_sha,
                        workers=4,
                        parallel_min_bytes=128 * 1024,
                        chunk_bytes=64 * 1024,
                    )
            self.assertEqual(saved, dest)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertGreaterEqual(state['range_calls'], 9)
            self.assertEqual(state['stream_calls'], 0)

    def test_parallel_range_falls_back_to_sequential_when_server_returns_200(self):
        payload = os.urandom(300 * 1024)
        fake_req, state = _make_fake_drive_requests(payload, support_range=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / 'fallback.ninfer'
            with patch.dict(sys.modules, {'requests': fake_req}):
                saved = _download_from_drive(
                    'fid-1',
                    'tok-xyz',
                    dest,
                    workers=4,
                    parallel_min_bytes=128 * 1024,
                    chunk_bytes=64 * 1024,
                )
            self.assertEqual(saved, dest)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertGreater(state['stream_calls'], 0)

    def test_small_file_uses_sequential_path_directly(self):
        payload = os.urandom(32 * 1024)
        fake_req, state = _make_fake_drive_requests(payload, support_range=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / 'small.bin'
            with patch.dict(sys.modules, {'requests': fake_req}):
                _download_from_drive(
                    'fid-1',
                    'tok-xyz',
                    dest,
                    workers=4,
                    parallel_min_bytes=128 * 1024,
                    chunk_bytes=64 * 1024,
                )
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual(state['range_calls'], 0)
            self.assertEqual(state['stream_calls'], 1)

    def test_unbound_v14_l4_preset_is_registered_and_validates_on_l4(self):
        preset = next(p for p in LLM_PRESETS if p['id'] == 'qwen4-35b-a3b-unbound-l4-ninfer')
        self.assertEqual(preset['engine'], 'ninfer')
        self.assertEqual(preset['ninfer_profile'], 'l4_sm89')
        self.assertEqual(preset['filename'], 'Qwen4-35B-A3B-Unbound-v1.4-IQ4_XS-MTP1207-DFlash2-Q8_0-Vision.ninfer')
        self.assertEqual(preset['aux_filename'], 'Qwen4-Engram-IQ4_NL.ninfer')
        self.assertEqual(preset['model_alias'], 'qwen4-35b-a3b-unbound')

        cfg = normalize_llm_config({'preset_id': 'qwen4-35b-a3b-unbound-l4-ninfer'})
        self.assertEqual(cfg['gpu'], 'L4')
        self.assertEqual(cfg['ctx_size'], 262144)
        self.assertEqual(validate_ninfer_gpu_compatibility(cfg, ['L4'], gpu_strategy='single'), ['L4'])


if __name__ == '__main__':
    unittest.main()
