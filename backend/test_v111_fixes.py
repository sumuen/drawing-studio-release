import asyncio
import base64
import hashlib
import http.server
import importlib
import json
import os
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import main
from backend.auth import LOGIN_RATE_LIMIT_MAX_FAILURES
from backend.cu_accounting import CuLedger
from backend.drive import Drive
from backend.llm_runtime import (
    LlmRuntime,
    LLM_PRESETS,
    _pack,
    _unpack,
    normalize_llm_config,
    validate_ninfer_gpu_compatibility,
)
from backend.model_catalog import CATALOG_MODELS
from backend.model_downloader import (
    DEFAULT_UPLOAD_CHUNK_BYTES,
    DriveModelDownloader,
    _resolve_default_chunk_bytes,
    validate_remote_url,
)
from backend.oauth_flow import OAuthFlowManager
from backend.runtime import AdapterError, OAuth, parse_expires_at


class _DummyDb:
    def __init__(self):
        self.tables = {'models': {}, 'model_download_jobs': {}, 'settings': {'main': {'id': 'main'}}}

    def get(self, table, key):
        return dict(self.tables.get(table, {}).get(key, {})) or None

    def save(self, table, row):
        tbl = self.tables.setdefault(table, {})
        key = row.get('id')
        cur = dict(tbl.get(key, {}))
        cur.update(row)
        tbl[key] = cur
        return cur

    def list(self, table):
        return [dict(v) for v in self.tables.get(table, {}).values()]

    def delete(self, table, key):
        self.tables.get(table, {}).pop(key, None)


class _RangeServeHandler(http.server.BaseHTTPRequestHandler):
    payload = b''

    def log_message(self, fmt, *args):
        return

    def do_HEAD(self):
        self.send_response(200)
        self.send_header('Content-Length', str(len(self.payload)))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()

    def do_GET(self):
        rng = self.headers.get('Range') or ''
        if rng.startswith('bytes='):
            start_s, _, end_s = rng[6:].partition('-')
            start = int(start_s or 0)
            end = int(end_s) if end_s else (len(self.payload) - 1)
            chunk = self.payload[start:end + 1]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(self.payload)}')
            self.send_header('Content-Length', str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header('Content-Length', str(len(self.payload)))
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()
            self.wfile.write(self.payload)


class _OAuthDriveDouble:
    """Minimal Drive double with oauth attribute so _run_server_job exercises real persistent PUT streaming."""

    def __init__(self):
        self.folders_map = {'root': 'f-root', 'models': 'f-models', 'llm': 'f-llm', 'checkpoints': 'f-ckpt'}
        self.uploaded_bytes = 0
        self.uploaded_hash = hashlib.sha256()
        self.upload_url = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=sess-1'

        class _FakeOAuth:
            async def token(self, force=False, account_id=None):
                return 'drive-tok-1'

        self.oauth = _FakeOAuth()

    def is_configured(self):
        return True

    async def folders(self):
        return dict(self.folders_map)

    async def list_files(self, kind):
        return []

    async def find_in_folder(self, parent_id, name):
        return []

    async def create_resumable_session(self, parent_id, name, *, total_size=None, mime='application/octet-stream'):
        self.uploaded_bytes = 0
        self.uploaded_hash = hashlib.sha256()
        return self.upload_url

    async def trash(self, file_id):
        pass


class _FakeKernelWs:
    def __init__(self, *, handler, fail_on_send=False):
        self._handler = handler
        self._fail_on_send = fail_on_send
        self.state = SimpleNamespace(name='OPEN')
        self._out: asyncio.Queue = asyncio.Queue()

    async def send(self, raw):
        if self._fail_on_send:
            raise RuntimeError('ws_send_failed')
        msg = _unpack(raw)
        msgid = msg['header']['msg_id']
        code = msg['content']['code']
        replies = await self._handler(msgid, code)
        for reply in replies:
            await self._out.put(_pack(reply))
        if not replies:
            await self._out.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._out.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self):
        self.state = SimpleNamespace(name='CLOSED')


class V111FixesTests(unittest.IsolatedAsyncioTestCase):
    async def test_downloader_chunk_env_bounded_tracemalloc_and_persistent_client(self):
        self.assertEqual(DEFAULT_UPLOAD_CHUNK_BYTES, 8 * 1024 * 1024)
        with patch.dict(os.environ, {'DRAWING_DOWNLOAD_CHUNK_MB': '0'}):
            self.assertEqual(_resolve_default_chunk_bytes(), 1 * 1024 * 1024)
        with patch.dict(os.environ, {'DRAWING_DOWNLOAD_CHUNK_MB': '100'}):
            self.assertEqual(_resolve_default_chunk_bytes(), 32 * 1024 * 1024)
        with patch.dict(os.environ, {'DRAWING_DOWNLOAD_CHUNK_MB': '12'}):
            self.assertEqual(_resolve_default_chunk_bytes(), 12 * 1024 * 1024)
        with patch.dict(os.environ, {'DRAWING_DOWNLOAD_CHUNK_MB': 'not-int'}):
            self.assertEqual(_resolve_default_chunk_bytes(), DEFAULT_UPLOAD_CHUNK_BYTES)

        payload = b'A' * (10 * 1024 * 1024)  # 10 chunks @ 1 MiB -> prove peak memory << file size
        expected_sha = hashlib.sha256(payload).hexdigest()

        class _H(_RangeServeHandler):
            pass

        _H.payload = payload
        srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                db = _DummyDb()
                drive = _OAuthDriveDouble()
                downloader = DriveModelDownloader(
                    db,
                    drive,
                    lambda: None,
                    lambda: None,
                    lambda ev, d: None,
                    root,
                    allow_private_urls=True,
                    chunk_size=1024 * 1024,
                )

                # Reject non-Google upload host directly
                with self.assertRaises(AdapterError):
                    await downloader._drive_put_chunk(
                        'https://evil.example/upload',
                        memoryview(b'abc'),
                        3,
                        content_range='bytes 0-2/3',
                        mime='application/octet-stream',
                    )

                real_async_client = httpx.AsyncClient
                put_client_ids = set()

                class _CountingAsyncClient(real_async_client):
                    async def put(self, url, *, content=None, headers=None, **kw):
                        if 'googleapis.com' in str(url):
                            put_client_ids.add(id(self))
                            if isinstance(content, (bytes, bytearray, memoryview)):
                                drive.uploaded_hash.update(content)
                                drive.uploaded_bytes += len(content)
                            elif hasattr(content, '__aiter__'):
                                async for part in content:
                                    drive.uploaded_hash.update(part)
                                    drive.uploaded_bytes += len(part)
                            elif content is not None:
                                for part in content:
                                    drive.uploaded_hash.update(part)
                                    drive.uploaded_bytes += len(part)
                            total_so_far = drive.uploaded_bytes
                            if total_so_far < len(payload):
                                return httpx.Response(308, headers={'Range': f'bytes=0-{total_so_far - 1}'})
                            return httpx.Response(
                                200,
                                json={
                                    'id': 'drv-stream-1',
                                    'name': 'bounded.gguf',
                                    'size': str(len(payload)),
                                    'mimeType': 'application/octet-stream',
                                },
                            )
                        return await super().put(url, content=content, headers=headers, **kw)

                def client_factory(*args, **kwargs):
                    return _CountingAsyncClient(*args, **kwargs)

                tracemalloc.start()
                try:
                    with patch('backend.model_downloader.httpx.AsyncClient', client_factory):
                        res = await downloader.enqueue({
                            'url': f'http://127.0.0.1:{port}/bounded.gguf',
                            'kind': 'llm',
                            'filename': 'bounded.gguf',
                            'mode': 'server',
                            'sha256': expected_sha,
                        })
                        job_id = res['jobs'][0]['id']
                        for _ in range(100):
                            cur = downloader.get_job(job_id)
                            if cur['status'] in {'completed', 'error', 'cancelled'}:
                                break
                            await asyncio.sleep(0.05)
                    current_mem, peak_mem = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()

                cur = downloader.get_job(job_id)
                self.assertEqual(cur['status'], 'completed', cur)
                self.assertEqual(len(put_client_ids), 1)
                self.assertEqual(drive.uploaded_bytes, len(payload))
                self.assertEqual(drive.uploaded_hash.hexdigest(), expected_sha)
                self.assertEqual(downloader._cancels, {})
                self.assertNotIn(job_id, downloader._last_persist_at)
                # Bounded Python heap overhead across 10 chunks (staging buffer is 1 MiB + lazy httpx imports)
                self.assertLess(peak_mem, 6 * 1024 * 1024)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_validate_remote_url_fake_ip_and_proxy_dns(self):
        clean_env = {k: '' for k in ('HTTP_PROXY', 'https_proxy', 'HTTPS_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')}
        with patch.dict(os.environ, clean_env, clear=False):
            with self.assertRaises(AdapterError):
                validate_remote_url('https://198.18.0.1/model.gguf')
            with self.assertRaises(AdapterError):
                validate_remote_url('https://foo.local/model.gguf')
            # Domain resolving to 198.18.0.x (TUN Fake-IP) succeeds without proxy
            fake_ip_info = [(2, 1, 6, '', ('198.18.0.42', 443))]
            with patch('backend.model_downloader.socket.getaddrinfo', return_value=fake_ip_info):
                self.assertEqual(
                    validate_remote_url('https://huggingface.co/model.ninfer'),
                    'https://huggingface.co/model.ninfer',
                )
            # Domain resolving to loopback/metadata/private still rejected
            for bad_ip in ('127.0.0.1', '10.0.0.5', '169.254.169.254'):
                with patch('backend.model_downloader.socket.getaddrinfo', return_value=[(2, 1, 6, '', (bad_ip, 443))]):
                    with self.assertRaises(AdapterError):
                        validate_remote_url('https://huggingface.co/model.ninfer')
            # resolve_dns=False (Colab mode) skips getaddrinfo completely
            with patch('backend.model_downloader.socket.getaddrinfo', side_effect=AssertionError('must not resolve DNS')):
                self.assertEqual(
                    validate_remote_url('https://huggingface.co/model.ninfer', resolve_dns=False),
                    'https://huggingface.co/model.ninfer',
                )
            self.assertEqual(
                validate_remote_url('http://127.0.0.1:8080/a.gguf', allow_private=True),
                'http://127.0.0.1:8080/a.gguf',
            )

        with patch.dict(os.environ, {'HTTPS_PROXY': 'http://127.0.0.1:7890'}, clear=False):
            # Outbound proxy skips DNS resolution for domain URLs
            with patch('backend.model_downloader.socket.getaddrinfo', side_effect=AssertionError('proxy must skip DNS')):
                self.assertEqual(
                    validate_remote_url('https://huggingface.co/model.ninfer'),
                    'https://huggingface.co/model.ninfer',
                )
            # Literal Fake-IP is still blocked even when proxy env is set
            with self.assertRaises(AdapterError):
                validate_remote_url('https://198.18.0.2/model.ninfer')

    def test_pr13_spk1337_l4_preset_catalog_and_migration(self):
        expected_fn = 'Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer'
        expected_sha = '93d0d106209dfe75c1b66d57847b02f89b969dfadfc3c12b2d531ff5a60b9f76'

        preset = next(p for p in LLM_PRESETS if p['id'] == 'qwen4-35b-a3b-l4-ninfer')
        self.assertEqual(preset['filename'], expected_fn)
        self.assertEqual(preset['expected_sha256'], expected_sha)

        cat = next(m for m in CATALOG_MODELS if m['id'] == 'qwen4-heretic-v2-iq4xs-ninfer')
        self.assertEqual(cat['filename'], expected_fn)
        self.assertEqual(cat['repo_path'], expected_fn)
        self.assertEqual(cat['sha256'], expected_sha)

        migrated = normalize_llm_config({
            'preset_id': 'qwen4-35b-a3b-l4-ninfer',
            'filename': 'Qwen4-Heretic-V2-IQ4_XS-Vision-MTP-DFlash2-Q8_0.ninfer',
        })
        self.assertEqual(migrated['filename'], expected_fn)

    async def test_validate_ninfer_gpu_compatibility_and_reserve_start(self):
        self.assertEqual(validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'l4_sm89'}, ['L4']), ['L4'])
        self.assertEqual(validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'g4_sm120a'}, ['G4']), ['G4'])
        self.assertEqual(
            validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'l4_sm89'}, ['T4', 'L4'], gpu_strategy='fallback'),
            ['L4'],
        )
        with self.assertRaises(AdapterError):
            validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'l4_sm89'}, ['G4'], gpu_strategy='single')
        with self.assertRaises(AdapterError):
            validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'g4_sm120a'}, ['L4'], gpu_strategy='single')
        with self.assertRaises(AdapterError):
            validate_ninfer_gpu_compatibility({'engine': 'ninfer', 'ninfer_profile': 'l4_sm89'}, ['T4', 'V100'], gpu_strategy='fallback')

        with tempfile.TemporaryDirectory() as tmp:
            rt = LlmRuntime(lambda: {}, data_dir=Path(tmp))
            with self.assertRaises(AdapterError):
                rt.reserve_start({'preset_id': 'qwen4-35b-a3b-l4-ninfer', 'gpu': 'G4', 'gpu_strategy': 'single'})
            self.assertEqual(rt.handle['state'], 'off')

    def test_cu_ledger_unbound_session_not_recorded_as_completed_or_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = CuLedger(Path(tmp) / 'cu_ledger.json')
            ledger.start_session('llm', account_id='acc1', gpu='L4', model='qwen4', endpoint=None, started_at=100.0)
            self.assertEqual(ledger._active_scopes_for_account('acc1'), [])

            rec = ledger.end_session('llm', reason='failed', ended_at=115.0)
            self.assertIsNotNone(rec)
            self.assertEqual(rec['reason'], 'failed')
            self.assertIsNone(ledger.data['scopes']['llm']['active_session'])
            self.assertEqual(ledger.data['scopes']['llm']['session_count'], 0)
            self.assertEqual(ledger.data['scopes']['llm']['history'], [])
            self.assertEqual(ledger.data['scopes']['llm']['total_cu_used'], 0.0)

            ledger.bind_endpoint('llm', 'ep-1', gpu='L4', model='qwen4', account_id='acc1', start_balance=500.0, now=200.0)
            active = ledger._active_scopes_for_account('acc1')
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]['endpoint'], 'ep-1')
            self.assertEqual(active[0]['start_balance'], 500.0)
            ledger.end_session('llm', reason='stopped', ended_at=260.0)
            self.assertEqual(ledger.data['scopes']['llm']['session_count'], 1)
            self.assertEqual(len(ledger.data['scopes']['llm']['history']), 1)

    def test_colab_bootstrap_alive_reaps_zombies(self):
        boot = importlib.import_module('colab.bootstrap')
        llm_boot = importlib.import_module('colab.llm_bootstrap')
        real_open = open

        class _FakeProcFile:
            def __init__(self, body):
                self._lines = iter(body.splitlines(keepends=True))

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def __iter__(self):
                return self._lines

        def make_open(status_body):
            def _open(path, *a, **kw):
                if str(path) == '/proc/4242/status':
                    return _FakeProcFile(status_body)
                return real_open(path, *a, **kw)
            return _open

        for mod in (boot, llm_boot):
            wait_calls = []
            wnohang = getattr(os, 'WNOHANG', 1)
            with (
                patch.object(mod.os, 'kill', return_value=None),
                patch.object(mod.os, 'WNOHANG', wnohang, create=True),
                patch.object(mod.os, 'waitpid', side_effect=lambda pid, flags: wait_calls.append((pid, flags)) or (pid, 0)),
                patch('builtins.open', make_open('Name:\tpython3\nState:\tZ (zombie)\n')),
            ):
                self.assertFalse(mod._alive(4242))
            self.assertEqual(wait_calls, [(4242, wnohang)])

            with (
                patch.object(mod.os, 'kill', return_value=None),
                patch('builtins.open', make_open('Name:\tpython3\nState:\tS (sleeping)\n')),
            ):
                self.assertTrue(mod._alive(4242))

    async def test_drive_download_path_lock_and_416_reset(self):
        payload = b'0123456789ABCDEF' * 1024
        expected_md5 = hashlib.md5(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = _DummyDb()
            drive = Drive(lambda: db.get('settings', 'main'))

            async def fake_token(force=False, account_id=None):
                return 'tok-dl'

            async def fake_metadata(ident):
                return {
                    'id': ident,
                    'name': 'model.bin',
                    'size': str(len(payload)),
                    'modifiedTime': '2026-12-10T00:00:00Z',
                    'md5Checksum': expected_md5,
                }

            drive.oauth.token = fake_token
            drive.metadata = fake_metadata

            get_calls = []
            in_flight = 0
            max_in_flight = 0

            class _StreamResp:
                def __init__(self, status_code, body, headers=None):
                    self.status_code = status_code
                    self._body = body
                    self.headers = headers or {}

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

                async def aiter_bytes(self, n):
                    await asyncio.sleep(0.02)
                    if self._body:
                        yield self._body

            class _DLClient:
                def __init__(self, *a, **kw):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    return False

                def stream(self, method, url, params=None, headers=None):
                    nonlocal in_flight, max_in_flight
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                    get_calls.append(dict(headers or {}))
                    rng = (headers or {}).get('Range')
                    if rng:
                        in_flight -= 1
                        return _StreamResp(416, b'')
                    return _StreamResp(200, payload)

            # Wrap aiter_bytes decrement properly
            orig_stream = _DLClient.stream

            class _DLClientTracked(_DLClient):
                def stream(self, method, url, params=None, headers=None):
                    nonlocal in_flight
                    resp = orig_stream(self, method, url, params=params, headers=headers)
                    orig_iter = resp.aiter_bytes
                    if resp.status_code == 200:
                        async def tracked_iter(n):
                            nonlocal in_flight
                            try:
                                async for ch in orig_iter(n):
                                    yield ch
                            finally:
                                in_flight -= 1
                        resp.aiter_bytes = tracked_iter
                    return resp

            dest = root / 'model.bin'
            partial = root / 'model.bin.part'
            partial.write_bytes(b'stale-part' * 10)
            (root / 'model.bin.part.json').write_text(json.dumps({
                'id': 'file-id-1',
                'size': str(len(payload)),
                'modifiedTime': '2026-12-10T00:00:00Z',
                'md5Checksum': expected_md5,
            }), encoding='utf-8')

            with patch('backend.drive.httpx.AsyncClient', _DLClientTracked):
                r1, r2 = await asyncio.gather(
                    drive.download('file-id-1', dest),
                    drive.download('file-id-1', dest),
                )
            self.assertEqual(r1, str(dest))
            self.assertEqual(r2, str(dest))
            self.assertEqual(dest.read_bytes(), payload)
            # Serialized: never >1 concurrent stream on same path; 1st hit 416->reset->200, 2nd skipped as already valid
            self.assertEqual(max_in_flight, 1)
            self.assertEqual(len(get_calls), 2)
            self.assertIn('Range', get_calls[0])
            self.assertNotIn('Range', get_calls[1])
            self.assertFalse(partial.exists())

    async def test_sse_events_bounded_queue_and_cleanup(self):
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with patch.object(main, 'listeners', {q}):
            for i in range(300):
                main.emit('tick', i)
        self.assertEqual(q.qsize(), 256)
        self.assertEqual(q.get_nowait(), {'event': 'tick', 'data': 44})

        # Unconsumed events() call must not leak into main.listeners; closed stream cleans up
        fake_listeners = set()
        checks = iter([False, True])

        class _FakeReq:
            async def is_disconnected(self):
                return next(checks, True)

        with patch.object(main, 'listeners', fake_listeners):
            resp = await main.events(_FakeReq())
            self.assertEqual(len(fake_listeners), 0)
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            self.assertEqual(len(fake_listeners), 0)
            self.assertTrue(chunks and ': connected' in chunks[0])

    async def test_llm_runtime_keepalive_concurrency_eof_retry_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = root / 'colab.json'
            cred.write_text(json.dumps({
                'client_id': 'c', 'client_secret': 's', 'refresh_token': 'r',
                'access_token': 'tok', 'expires_at': 9999999999,
            }))
            rt = LlmRuntime(lambda: {'colab_credentials_file': str(cred)}, lambda *a: None, data_dir=root)
            rt.handle = {
                'state': 'ready',
                'engine': 'ninfer',
                'endpoint': 'ep-ws-1',
                'proxy_url': 'https://proxy',
                'proxy_token': 'ptok',
                'proxy_expires_at': 9999999999,
                'model_alias': 'qwen4',
            }

            kernel_posts = 0
            ws_connects = 0

            async def handle_cell(msgid, code):
                if 'LLM_HEAD:' in code or 'STREAM' in code or 'iter_lines' in code:
                    data_line = f'LLM_DATA:{base64.b64encode(b"chunk-1").decode("ascii")}\n'
                    return [
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'stream'}, 'content': {'name': 'stdout', 'text': 'LLM_HEAD:{"status": 200, "content_type": "text/event-stream"}\n' + data_line + 'LLM_END\n'}},
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'execute_reply'}, 'content': {'status': 'ok'}},
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'status'}, 'content': {'execution_state': 'idle'}},
                    ]
                if 'ninfer-serve.log' in code:
                    return [
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'stream'}, 'content': {'name': 'stdout', 'text': 'log-line-1\n'}},
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'execute_reply'}, 'content': {'status': 'ok'}},
                        {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'status'}, 'content': {'execution_state': 'idle'}},
                    ]
                resp_json = json.dumps({'status': 200, 'headers': {}, 'body': base64.b64encode(b'{"ok":1}').decode('ascii')})
                return [
                    {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'stream'}, 'content': {'name': 'stdout', 'text': f'LLM_HTTP:{resp_json}\n'}},
                    {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'execute_reply'}, 'content': {'status': 'ok'}},
                    {'parent_header': {'msg_id': msgid}, 'header': {'msg_type': 'status'}, 'content': {'execution_state': 'idle'}},
                ]

            shared_ws = _FakeKernelWs(handler=handle_cell)

            class _ConnCM:
                def __init__(self, ws_obj):
                    self._ws = ws_obj

                async def __aenter__(self):
                    nonlocal ws_connects
                    ws_connects += 1
                    return self._ws

                async def __aexit__(self, *a):
                    return False

            http_get_gate = asyncio.Event()
            lock_observed_during_get = []

            class _FakeHttpClient:
                is_closed = False

                async def post(self, url, **kw):
                    nonlocal kernel_posts
                    if url.endswith('/api/kernels'):
                        kernel_posts += 1
                        return httpx.Response(201, json={'id': f'kid-{kernel_posts}'})
                    return httpx.Response(200)

                async def get(self, url, **kw):
                    lock_observed_during_get.append(rt._proxy_pool_lock.locked())
                    if not http_get_gate.is_set():
                        await http_get_gate.wait()
                    return httpx.Response(200, json={'id': 'kid-1'})

                async def delete(self, url, **kw):
                    return httpx.Response(200)

                async def aclose(self):
                    pass

            rt._proxy_http_client = _FakeHttpClient()
            rt._proxy_http_loop = asyncio.get_running_loop()

            # 1) Keep-alive WS reuse across two sequential proxy_http calls
            with patch('backend.llm_runtime.connect', lambda *a, **k: _ConnCM(shared_ws)):
                st1, _, body1 = await rt.proxy_http('GET', '/v1/models')
                st2, _, body2 = await rt.proxy_http('GET', '/v1/models')
                self.assertEqual((st1, body1), (200, b'{"ok":1}'))
                self.assertEqual((st2, body2), (200, b'{"ok":1}'))
                self.assertEqual(kernel_posts, 1)
                self.assertEqual(ws_connects, 1)

                # 2) open_stream EOF preserves healthy slot & does not cancel pump
                sc, _, byte_gen = await rt.open_stream('POST', '/v1/chat/completions', payload={'stream': True})
                self.assertEqual(sc, 200)
                collected = [b async for b in byte_gen]
                self.assertEqual(b''.join(collected), b'chunk-1')
                self.assertEqual(ws_connects, 1)
                self.assertEqual(len(rt._proxy_idle), 1)

                # 3) read_server_logs reuses idle open slot without new kernel POST
                exec_called = False
                async def fail_exec(*a, **k):
                    nonlocal exec_called
                    exec_called = True
                    return {'stdout': ''}
                rt.execute = fail_exec
                logs_out = await rt.read_server_logs(50)
                self.assertIn('log-line-1', logs_out)
                self.assertFalse(exec_called)
                self.assertEqual(kernel_posts, 1)

                # Fallback execute uses timeout >= 45 when pool empty
                saved_idle = list(rt._proxy_idle)
                rt._proxy_idle.clear()
                seen_timeout = []
                async def fake_exec(code, **kw):
                    seen_timeout.append(kw.get('timeout'))
                    return {'stdout': 'fallback-log\n'}
                rt.execute = fake_exec
                self.assertEqual(await rt.read_server_logs(20), 'fallback-log\n')
                self.assertGreaterEqual(seen_timeout[0], 45)
                rt._proxy_idle.extend(saved_idle)

            # 4) _acquire_proxy_slot does NOT hold _proxy_pool_lock across slow HTTP GET
            rt._proxy_idle[0]['verified_at'] = 0.0
            rt._proxy_idle[0]['ws'] = None
            t_acq = asyncio.create_task(rt._acquire_proxy_slot('https://proxy', 'ptok'))
            await asyncio.sleep(0.02)
            # Must be able to acquire _proxy_pool_lock immediately while GET is blocked
            await asyncio.wait_for(rt._proxy_pool_lock.acquire(), timeout=0.2)
            rt._proxy_pool_lock.release()
            http_get_gate.set()
            got_slot = await t_acq
            self.assertEqual(got_slot['kid'], 'kid-1')
            self.assertEqual(lock_observed_during_get, [False])

            # 5) Pre-send retry-once recovers; post-send failure does NOT retry
            rt._proxy_idle.clear()
            fail_send_ws = _FakeKernelWs(handler=handle_cell, fail_on_send=True)
            ok_ws = _FakeKernelWs(handler=handle_cell)
            seq = [_ConnCM(fail_send_ws), _ConnCM(ok_ws)]
            with patch('backend.llm_runtime.connect', lambda *a, **k: seq.pop(0)):
                st3, _, body3 = await rt.proxy_http('GET', '/v1/models')
                self.assertEqual((st3, body3), (200, b'{"ok":1}'))
                self.assertEqual(len(seq), 0)

            rt._proxy_idle.clear()

            send_calls_after_send = 0

            async def boom_after_send(msgid, code):
                nonlocal send_calls_after_send
                send_calls_after_send += 1
                return []  # EOF before reply+idle after sent=True -> AdapterError

            post_send_fail_ws = _FakeKernelWs(handler=boom_after_send)

            with patch('backend.llm_runtime.connect', lambda *a, **k: _ConnCM(post_send_fail_ws)):
                with self.assertRaises(AdapterError):
                    await rt.proxy_http('GET', '/v1/models')
                self.assertEqual(send_calls_after_send, 1)

            await rt._close_proxy_pool()

    def test_issue10_security_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = main.Database(root / 'studio.sqlite3')
            pw_hash = main.password_hash('init-secret')
            db.save('settings', {'id': 'main', 'password_hash': pw_hash, 'theme': 'system'})
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('ws-client')['key']

            ws_calls = []

            class _FakeComfy:
                async def websocket_proxy(self, websocket):
                    ws_calls.append('proxied')
                    await websocket.accept()
                    await websocket.send_text('hello')
                    await websocket.close()

            with (
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'comfy', _FakeComfy()),
                patch.object(main, 'drive', None),
                patch.object(main, 'runtime', None),
                patch.object(main, 'llm_runtime', None),
                patch.object(main, 'tasks', None),
            ):
                client = TestClient(main.app)

                # 0) Unauthenticated browser navigation to /comfy/ redirects to login page,
                #    while non-HTML / API paths still return 401 JSON.
                r_comfy_html = client.get('/comfy/', headers={'Accept': 'text/html'}, follow_redirects=False)
                self.assertEqual(r_comfy_html.status_code, 302)
                self.assertEqual(r_comfy_html.headers.get('location'), '/')
                r_comfy_api = client.get('/comfy/', headers={'Accept': 'application/json'}, follow_redirects=False)
                self.assertEqual(r_comfy_api.status_code, 401)
                r_comfy_sub = client.get('/comfy/system_stats', headers={'Accept': 'text/html'}, follow_redirects=False)
                self.assertEqual(r_comfy_sub.status_code, 401)

                # 1) Login -> session cookie (SameSite=Lax for cross-site links like Raft -> /comfy/)
                r_login = client.post('/api/auth/login', json={'password': 'init-secret'})
                self.assertEqual(r_login.status_code, 200)
                self.assertIn('samesite=lax', (r_login.headers.get('set-cookie') or '').lower())
                old_cookie = client.cookies.get('drawing_session')
                self.assertTrue(old_cookie)

                # 2) /comfy/ws Origin check for session cookies vs API keys
                with self.assertRaises(WebSocketDisconnect) as ctx_evil:
                    with client.websocket_connect('/comfy/ws', headers={'Origin': 'https://evil.example', 'Cookie': f'drawing_session={old_cookie}'}):
                        pass
                self.assertEqual(ctx_evil.exception.code, 4403)

                with self.assertRaises(WebSocketDisconnect) as ctx_missing:
                    with client.websocket_connect('/comfy/ws', headers={'Cookie': f'drawing_session={old_cookie}'}):
                        pass
                self.assertEqual(ctx_missing.exception.code, 4403)

                with client.websocket_connect('/comfy/ws', headers={'Origin': 'http://testserver', 'Cookie': f'drawing_session={old_cookie}'}) as ws:
                    self.assertEqual(ws.receive_text(), 'hello')

                api_client = TestClient(main.app)
                with api_client.websocket_connect('/comfy/ws', headers={'Authorization': f'Bearer {api_key}'}) as ws:
                    self.assertEqual(ws.receive_text(), 'hello')
                self.assertEqual(len(ws_calls), 2)

                # 3) PATCH /api/settings writable field whitelist
                r_patch = client.patch(
                    '/api/settings',
                    json={
                        'theme': 'dark',
                        'password_hash': 'forged:hash',
                        'colab_credentials_file': '/etc/passwd',
                        'arbitrary_injected': True,
                    },
                    headers={'Authorization': f'Bearer {api_key}'},
                )
                self.assertEqual(r_patch.status_code, 200)
                saved = db.get('settings', 'main')
                self.assertEqual(saved['theme'], 'dark')
                self.assertEqual(saved['password_hash'], pw_hash)
                self.assertNotIn('colab_credentials_file', saved)
                self.assertNotIn('arbitrary_injected', saved)

                # 4) Password change invalidates old session & rotates caller session cookie
                r_pw = client.patch('/api/settings', json={'password': 'new-secret'})
                self.assertEqual(r_pw.status_code, 200)
                self.assertFalse(auth_obj.has_session_token(old_cookie))
                # Explicit old cookie header rejected by Auth.check / request
                stale_client = TestClient(main.app)
                stale_client.cookies.set('drawing_session', old_cookie)
                r_stale = stale_client.get('/api/settings')
                self.assertEqual(r_stale.status_code, 401)
                # Active cookie jar received rotated token and stays authenticated
                self.assertEqual(client.get('/api/settings').status_code, 200)

                # Password reset via Bearer key clears ALL sessions completely
                r_pw_bearer = client.patch(
                    '/api/settings',
                    json={'password': 'third-secret'},
                    headers={'Authorization': f'Bearer {api_key}'},
                )
                self.assertEqual(r_pw_bearer.status_code, 200)
                self.assertEqual(auth_obj.sessions, {})

                # 5) /api/auth/login per-IP rate limit -> HTTP 429 after 10 failures
                rl_client = TestClient(main.app)
                for _ in range(LOGIN_RATE_LIMIT_MAX_FAILURES):
                    r_bad = rl_client.post('/api/auth/login', json={'password': 'wrong-password'})
                    self.assertEqual(r_bad.status_code, 401)
                r_locked = rl_client.post('/api/auth/login', json={'password': 'third-secret'})
                self.assertEqual(r_locked.status_code, 429)

            # 6) OAuth token_uri whitelist & ISO 8601 expires_at
            cred_file = root / 'oauth_drive.json'
            drive_obj = Drive(lambda: {'drive_credentials_file': str(cred_file)})
            flows = OAuthFlowManager(None, drive_obj)
            with self.assertRaises(ValueError):
                asyncio.run(flows.import_credentials('drive', {
                    'credential_json': {
                        'client_id': 'cid',
                        'refresh_token': 'rtok',
                        'token_uri': 'https://evil.example/token',
                    },
                    'verify': False,
                }))

            imported = asyncio.run(flows.import_credentials('drive', {
                'credential_json': {
                    'client_id': 'cid',
                    'refresh_token': 'rtok',
                    'token_uri': 'https://oauth2.googleapis.com/token',
                    'access_token': 'cached-access',
                    'expires_at': '2035-01-01T00:00:00Z',
                },
                'verify': False,
            }))
            self.assertTrue(imported['ok'])
            self.assertIsNotNone(parse_expires_at('2035-01-01T00:00:00Z'))
            oa = OAuth(lambda: {'drive_credentials_file': str(cred_file)}, 'drive')
            self.assertEqual(asyncio.run(oa.token()), 'cached-access')
            self.assertTrue(flows.status('drive')['token_valid'])


if __name__ == '__main__':
    unittest.main()
