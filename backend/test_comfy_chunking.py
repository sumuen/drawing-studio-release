import hashlib
import http.server
import io
import os
import socketserver
import sys
import threading
import types
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from backend.comfy import (
    CHUNKED_RESPONSE_THRESHOLD,
    CHUNKED_UPLOAD_THRESHOLD,
    Comfy,
    HTTP_CODE,
)


class _LoopbackTestServer:
    def __init__(self, response_body: bytes):
        self.received_body = b''
        self.response_body = response_body
        parent = self

        class _LoopbackEndpoint(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get('Content-Length') or 0)
                parent.received_body = self.rfile.read(length)
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(len(parent.response_body)))
                self.end_headers()
                self.wfile.write(parent.response_body)

            def log_message(self, format, *args):
                pass

        self._httpd = socketserver.TCPServer(('127.0.0.1', 0), _LoopbackEndpoint)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._httpd.shutdown()
        self._httpd.server_close()


def _build_requests_stub():
    """Minimal stdlib-backed requests shim so Colab HTTP_CODE executes inside slim containers."""
    stub = types.ModuleType('requests')

    class _Response:
        def __init__(self, status_code: int, headers: dict[str, str], content: bytes):
            self.status_code = status_code
            self.headers = headers
            self.content = content

    def request(method, url, params=None, json=None, data=None, headers=None, timeout=60, allow_redirects=False):
        payload = data.read() if hasattr(data, 'read') else data
        req = urllib.request.Request(url, data=payload, headers=dict(headers or {}), method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _Response(resp.status, dict(resp.headers.items()), resp.read())

    stub.request = request
    return stub


class _FakeColabRuntime:
    def __init__(self, *, fail_after_stages: int | None = None):
        self.max_code_bytes = 0
        self.touch_count = 0
        self._stage_calls = 0
        self._fail_after_stages = fail_after_stages

    def touch_activity(self, *, persist: bool = False):
        self.touch_count += 1

    async def execute(self, code: str, timeout: int = 60, interrupt_on_timeout: bool = True):
        self.max_code_bytes = max(self.max_code_bytes, len(code.encode('utf-8')))
        if 'drawing_req_' in code and 'written' in code:
            self._stage_calls += 1
            if self._fail_after_stages is not None and self._stage_calls > self._fail_after_stages:
                raise RuntimeError('simulated mid-upload transport failure')
        buf = io.StringIO()
        ns = {}
        with patch.dict(sys.modules, {'requests': _build_requests_stub()}):
            with redirect_stdout(buf):
                exec(compile(code, '<fake-colab>', 'exec'), ns, ns)
        return {'stdout': buf.getvalue(), 'stderr': '', 'executionError': None}


def _http_code_for_ephemeral_port(port: int) -> str:
    return HTTP_CODE.replace('assert 8188 <= _p <= 8191', f'assert _p == {port}')


class ComfyChunkingTests(unittest.IsolatedAsyncioTestCase):
    async def test_small_payload_uses_single_frame_direct_path(self):
        small_req = os.urandom(64 * 1024)
        small_resp = b'ok-small-response'
        srv = _LoopbackTestServer(small_resp)
        try:
            rt = _FakeColabRuntime()
            comfy = Comfy(rt)
            with patch('backend.comfy.ALLOWED_PORTS', (srv.port,)):
                with patch('backend.comfy.HTTP_CODE', _http_code_for_ephemeral_port(srv.port)):
                    resp = await comfy.raw_request(
                        'POST', 'upload/image', data=small_req, port=srv.port
                    )
            self.assertEqual(resp['status'], 200)
            self.assertEqual(srv.received_body, small_req)
            self.assertEqual(resp['body'], small_resp)
        finally:
            srv.close()

    async def test_large_upload_and_download_are_chunked_below_ws_cap_and_cleaned(self):
        large_req = os.urandom(CHUNKED_UPLOAD_THRESHOLD * 3 + 524_288)
        large_resp = os.urandom(CHUNKED_RESPONSE_THRESHOLD + 1_100_000)
        srv = _LoopbackTestServer(large_resp)
        try:
            rt = _FakeColabRuntime()
            comfy = Comfy(rt)
            with patch('backend.comfy.ALLOWED_PORTS', (srv.port,)):
                with patch('backend.comfy.HTTP_CODE', _http_code_for_ephemeral_port(srv.port)):
                    resp = await comfy.raw_request(
                        'POST', 'upload/image', data=large_req, port=srv.port
                    )
            self.assertEqual(resp['status'], 200)
            self.assertEqual(hashlib.sha256(srv.received_body).hexdigest(), hashlib.sha256(large_req).hexdigest())
            self.assertEqual(hashlib.sha256(resp['body']).hexdigest(), hashlib.sha256(large_resp).hexdigest())
            # Every single Jupyter WS frame must stay comfortably under Colab's ~10 MiB cap.
            self.assertLess(rt.max_code_bytes, 4_500_000)
            self.assertGreater(rt.touch_count, 0)
            self.assertEqual(list(Path('/tmp').glob('drawing_req_*.bin')), [])
            self.assertEqual(list(Path('/tmp').glob('drawing_resp_*.bin')), [])
        finally:
            srv.close()

    async def test_mid_upload_failure_cleans_staged_temp_file(self):
        large_req = os.urandom(CHUNKED_UPLOAD_THRESHOLD * 2 + 1024)
        rt = _FakeColabRuntime(fail_after_stages=1)
        comfy = Comfy(rt)
        with self.assertRaises(RuntimeError):
            await comfy.raw_request('POST', 'upload/image', data=large_req, port=8188)
        self.assertEqual(list(Path('/tmp').glob('drawing_req_*.bin')), [])


if __name__ == '__main__':
    unittest.main()
