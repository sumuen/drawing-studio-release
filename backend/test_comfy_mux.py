"""End-to-end and unit tests for the dedicated ComfyUI Jupyter binary comm multiplexer."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
from unittest.mock import patch

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket
from starlette.requests import Request as StarletteRequest

from backend.comfy import Comfy, _StaticAssetCache
from backend.comfy_mux import (
    MuxDisconnectedError,
    pack_jupyter_frame,
    unpack_jupyter_frame,
)
from backend.runtime import AdapterError


def _make_requests_shim(port_map: dict[int, int]):
    mod, adapters_mod = types.ModuleType('requests'), types.ModuleType('requests.adapters')

    class HTTPAdapter:
        def __init__(self, pool_connections=10, pool_maxsize=10):
            pass

    class _StreamResponse:
        def __init__(self, cm):
            self._cm, self._resp = cm, None

        def __enter__(self):
            self._resp = self._cm.__enter__()
            self.status_code, self.headers = self._resp.status_code, dict(self._resp.headers)
            return self

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

        def iter_content(self, chunk_size=65536):
            return self._resp.iter_bytes(chunk_size=chunk_size)

    class Session:
        def __init__(self):
            self._client = httpx.Client(trust_env=False)

        def mount(self, prefix, adapter):
            pass

        def _rewrite(self, url: str) -> str:
            for logical_port, real_port in port_map.items():
                prefix = f'http://127.0.0.1:{logical_port}/'
                if url.startswith(prefix):
                    return f'http://127.0.0.1:{real_port}/' + url[len(prefix):]
            return url

        def request(self, method, url, params=None, data=None, headers=None, timeout=120, allow_redirects=False, stream=False):
            target = self._rewrite(url)
            content = data.read() if hasattr(data, 'read') else data
            kw = dict(params=params, content=content, headers=headers, timeout=timeout, follow_redirects=allow_redirects)
            return _StreamResponse(self._client.stream(method, target, **kw)) if stream else self._client.request(method, target, **kw)

        def get(self, url, timeout=10):
            return self.request('GET', url, timeout=timeout)

        def close(self):
            self._client.close()

    mod.Session, adapters_mod.HTTPAdapter, mod.adapters = Session, HTTPAdapter, adapters_mod
    return mod, adapters_mod


def _make_websocket_shim(port_map: dict[int, int]):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect as sync_ws_connect

    mod = types.ModuleType('websocket')

    class WebSocketTimeoutException(Exception):
        pass

    class _CompatWS:
        def __init__(self, conn):
            self._conn, self._timeout = conn, None

        def settimeout(self, timeout):
            self._timeout = timeout

        def recv_data(self, control_frame=True):
            try:
                msg = self._conn.recv(timeout=self._timeout)
            except TimeoutError:
                raise WebSocketTimeoutException() from None
            except ConnectionClosed:
                return 8, b''
            return (2, msg) if isinstance(msg, bytes) else (1, msg.encode('utf-8'))

        def send(self, text: str):
            self._conn.send(text)

        def send_binary(self, payload: bytes):
            self._conn.send(payload)

        def close(self):
            self._conn.close()

    def create_connection(url: str, timeout=10):
        for logical_port, real_port in port_map.items():
            prefix = f'ws://127.0.0.1:{logical_port}/'
            if url.startswith(prefix):
                url = f'ws://127.0.0.1:{real_port}/' + url[len(prefix):]
                break
        return _CompatWS(sync_ws_connect(url, open_timeout=timeout, max_size=None))

    mod.WebSocketTimeoutException, mod.create_connection = WebSocketTimeoutException, create_connection
    return mod


class _LoopbackServer:
    def __init__(self, app: FastAPI):
        self.app, self._server, self._thread, self.port = app, None, None, None

    def start(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(('127.0.0.1', 0))
        self.port = sock.getsockname()[1]
        sock.listen(64)
        self._sock = sock
        self._server = uvicorn.Server(uvicorn.Config(self.app, host='127.0.0.1', port=self.port, log_level='error'))
        self._thread = threading.Thread(target=self._server.run, kwargs={'sockets': [sock]}, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError('loopback server failed to start')
            time.sleep(0.02)

    def stop(self):
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            self._sock.close()
        except Exception:
            pass


class _FakeKernelHarness:
    """Loopback Jupyter HTTP/WS server that actually executes COMFY_MUX_KERNEL_CODE."""

    def __init__(self, comfy_port: int):
        self.comfy_port = comfy_port
        self.kernels: dict[str, dict] = {}
        self.deleted_kernels: list[str] = []
        self.wire_frames: list[tuple[dict, list[bytes]]] = []
        self.drop_next_http_op: str | None = None
        self.cleanup_count = 0
        self.server = _LoopbackServer(self._build_app())

    def _build_app(self) -> FastAPI:
        app, harness = FastAPI(), self

        @app.post('/api/kernels')
        async def create_kernel():
            kid = 'mux-' + uuid.uuid4().hex[:8]
            harness.kernels[kid] = {'ns': {}, 'targets': {}, 'comms': {}}
            return {'id': kid, 'name': 'python3'}

        @app.get('/api/kernels/{kid}')
        async def get_kernel(kid: str):
            return {'id': kid, 'name': 'python3'} if kid in harness.kernels else Response(status_code=404)

        @app.delete('/api/kernels/{kid}')
        async def delete_kernel(kid: str):
            harness.deleted_kernels.append(kid)
            harness.kernels.pop(kid, None)
            return Response(status_code=204)

        @app.websocket('/api/kernels/{kid}/channels')
        async def kernel_channels(ws: WebSocket, kid: str):
            if kid not in harness.kernels:
                await ws.close(code=1008)
                return
            await ws.accept()
            kstate, loop, send_q = harness.kernels[kid], asyncio.get_running_loop(), asyncio.Queue()

            async def _sender():
                while (frame := await send_q.get()) is not None:
                    try:
                        await ws.send_bytes(frame)
                    except Exception:
                        break

            sender_task = asyncio.create_task(_sender())

            class _FakeComm:
                def __init__(self, comm_id: str):
                    self.comm_id, self._msg_cb, self._close_cb = comm_id, None, None

                def on_msg(self, cb):
                    self._msg_cb = cb

                def on_close(self, cb):
                    self._close_cb = cb

                def send(self, data=None, metadata=None, buffers=None):
                    env = {
                        'header': {'msg_id': uuid.uuid4().hex, 'msg_type': 'comm_msg'},
                        'parent_header': {}, 'metadata': metadata or {}, 'channel': 'iopub',
                        'content': {'comm_id': self.comm_id, 'data': data or {}},
                    }
                    bufs = [bytes(b) for b in (buffers or [])]
                    harness.wire_frames.append((data or {}, bufs))
                    loop.call_soon_threadsafe(send_q.put_nowait, pack_jupyter_frame(env, bufs))

            fake_ipy = types.SimpleNamespace(
                kernel=types.SimpleNamespace(comm_manager=types.SimpleNamespace(
                    register_target=lambda name, fn: kstate['targets'].__setitem__(name, fn)
                ))
            )

            def _reply(msg_type, parent_id, content, channel='iopub'):
                send_q.put_nowait(pack_jupyter_frame({
                    'header': {'msg_id': uuid.uuid4().hex, 'msg_type': msg_type},
                    'parent_header': {'msg_id': parent_id} if parent_id else {},
                    'metadata': {}, 'channel': channel, 'content': content,
                }))

            try:
                while True:
                    packet = await ws.receive()
                    if packet['type'] == 'websocket.disconnect':
                        break
                    msg, bufs = unpack_jupyter_frame(packet.get('bytes') if packet.get('bytes') is not None else packet.get('text'))
                    mtype, mid, content = (msg.get('header') or {}).get('msg_type'), (msg.get('header') or {}).get('msg_id', ''), msg.get('content') or {}
                    if mtype == 'execute_request':
                        req_mod, adapters_mod = _make_requests_shim({8188: harness.comfy_port})
                        ws_mod = _make_websocket_shim({8188: harness.comfy_port})
                        kstate['ns']['get_ipython'] = lambda: fake_ipy
                        with patch.dict(sys.modules, {'requests': req_mod, 'requests.adapters': adapters_mod, 'websocket': ws_mod}):
                            exec(compile(content['code'], '<mux_kernel>', 'exec'), kstate['ns'])
                        _reply('execute_reply', mid, {'status': 'ok'}, channel='shell')
                        _reply('status', mid, {'execution_state': 'idle'})
                    elif mtype == 'comm_open':
                        cid = content['comm_id']
                        comm = _FakeComm(cid)
                        kstate['comms'][cid] = comm
                        if callable(kstate['ns'].get('_MUX_ACTIVE_CLEANUP')):
                            harness.cleanup_count += 1
                        kstate['targets'][content['target_name']](comm, msg)
                    elif mtype == 'comm_msg':
                        cid, op = content['comm_id'], (content.get('data') or {}).get('op')
                        if harness.drop_next_http_op and op == harness.drop_next_http_op:
                            harness.drop_next_http_op = None
                            await ws.close(code=1011)
                            break
                        comm = kstate['comms'].get(cid)
                        if comm and comm._msg_cb:
                            comm._msg_cb({'content': content, 'buffers': bufs})
                    elif mtype == 'comm_close':
                        comm = kstate['comms'].pop(content['comm_id'], None)
                        if comm and comm._close_cb:
                            comm._close_cb(msg)
            finally:
                send_q.put_nowait(None)
                await sender_task

        return app


class _FakeComfyServer:
    """Real loopback HTTP + WebSocket ComfyUI simulator."""

    def __init__(self):
        self.hits: dict[str, int] = {}
        self.large_blob = os.urandom(5 * 1024 * 1024 + 131072)
        self.large_blob_sha256 = hashlib.sha256(self.large_blob).hexdigest()
        self.server = _LoopbackServer(self._build_app())

    def _hit(self, key: str):
        self.hits[key] = self.hits.get(key, 0) + 1

    def _build_app(self) -> FastAPI:
        app, sim = FastAPI(), self

        @app.get('/system_stats')
        async def system_stats():
            sim._hit('/system_stats')
            return {'system': {'os': 'linux', 'comfyui_version': '0.50.0'}, 'devices': [{'name': 'A100'}]}

        @app.get('/slow')
        async def slow():
            await asyncio.sleep(0.15)
            return {'ok': True}

        @app.get('/object_info')
        async def object_info():
            sim._hit('/object_info')
            return {'LoadImage': {'padding': 'A' * 60000}, 'KSampler': {'padding': 'B' * 60000}}

        @app.get('/object_info/{cls}')
        async def object_info_single(cls: str):
            catalog = {'LoadImage': {'input': {'required': {}}}, 'KSampler': {'input': {'required': {}}}}
            return {cls: catalog[cls]} if cls in catalog else Response(status_code=404)

        @app.get('/')
        async def index_html():
            sim._hit('/')
            return Response(content='<!doctype html><html><head><title>Comfy</title></head><body>OK</body></html>', media_type='text/html; charset=utf-8')

        @app.get('/assets/index-deadbeef.js')
        async def hashed_asset(request: Request):
            sim._hit('/assets/index-deadbeef.js')
            etag = '"v1-deadbeef"'
            if request.headers.get('if-none-match') == etag:
                return Response(status_code=304, headers={'ETag': etag})
            # Mirrors real ComfyUI's blanket `Cache-Control: no-store` on .js files.
            return Response(
                content='console.log("comfy-bundle");' * 200,
                media_type='application/javascript; charset=utf-8',
                headers={'ETag': etag, 'Cache-Control': 'no-store'},
            )

        @app.get('/api/extensions')
        async def api_extensions():
            sim._hit('/api/extensions')
            return ['/extensions/core/index.js']

        @app.get('/extensions/core/index.js')
        async def ext_script():
            sim._hit('/extensions/core/index.js')
            return Response(
                content='export const ok = true;',
                media_type='application/javascript; charset=utf-8',
                headers={'ETag': '"ext-v1"', 'Cache-Control': 'no-store'},
            )

        @app.post('/upload/image')
        async def upload_image(request: Request):
            body = await request.body()
            return {'name': 'uploaded.bin', 'size': len(body), 'sha256': hashlib.sha256(body).hexdigest()}

        @app.get('/download/large.bin')
        async def download_large():
            return Response(content=sim.large_blob, media_type='application/octet-stream')

        @app.get('/queue')
        async def queue():
            return {'queue_running': [[0, 'pid-running']], 'queue_pending': []}

        @app.get('/history/{pid}')
        async def history(pid: str):
            return {pid: {'status': {'completed': True}, 'outputs': {'9': {'images': [{'filename': 'out.png'}]}}}}

        @app.websocket('/ws')
        async def comfy_ws(ws: WebSocket):
            await ws.accept()
            if ws.query_params.get('mode') == 'exec' or ws.query_params.get('clientId', '').startswith('exec-'):
                await ws.send_text(json.dumps({'type': 'crystools.monitor', 'data': {'gpu': 99}}))
                await ws.send_bytes(b'\x00\x01\x02preview')
                await ws.send_text(json.dumps({'type': 'execution_start', 'data': {'prompt_id': 'pid-1'}}))
                await ws.send_text(json.dumps({'type': 'progress', 'data': {'prompt_id': 'pid-1', 'value': 10, 'max': 20}}))
                await ws.send_text(json.dumps({'type': 'execution_success', 'data': {'prompt_id': 'pid-1'}}))
                try:
                    while True:
                        await ws.receive_text()
                except Exception:
                    pass
                return
            try:
                while True:
                    packet = await ws.receive()
                    if packet['type'] == 'websocket.disconnect':
                        break
                    if packet.get('text') is not None:
                        await ws.send_text('echo:' + packet['text'])
                    elif packet.get('bytes') is not None:
                        await ws.send_bytes(b'bin:' + packet['bytes'])
            except Exception:
                pass

        return app


class _FakeRuntime:
    def __init__(self, jupyter_port: int, endpoint: str = 'gpu-a100-test-1'):
        self.jupyter_port, self.touch_count = jupyter_port, 0
        self.handle = {'endpoint': endpoint, 'kernel_id': 'main-kernel-id'}

    async def _connection(self):
        return f'http://127.0.0.1:{self.jupyter_port}', 'test-proxy-token'

    def _save(self, **kwargs):
        self.handle.update(kwargs)

    def touch_activity(self, persist=False):
        self.touch_count += 1


class ComfyMuxFramingTests(unittest.TestCase):
    def test_jupyter_binary_frame_roundtrip_and_errors(self):
        msg = {'header': {'msg_type': 'comm_msg'}, 'content': {'data': {'op': 'ping'}}}
        frame0 = pack_jupyter_frame(msg)
        count, off0, off1 = struct.unpack('>III', frame0[:12])
        self.assertEqual((count, off0, off1), (2, 12, len(frame0)))
        self.assertEqual(unpack_jupyter_frame(frame0), (msg, []))

        bufs = [b'alpha', b'\x00\xff\x01' * 100, b'omega']
        self.assertEqual(unpack_jupyter_frame(pack_jupyter_frame(msg, bufs)), (msg, bufs))
        self.assertEqual(unpack_jupyter_frame(json.dumps(msg)), (msg, []))

        for bad in (b'short', struct.pack('>II', 0, 8), struct.pack('>III', 2, 20, 16) + b'x' * 20):
            with self.assertRaises(AdapterError):
                unpack_jupyter_frame(bad)


class ComfyMuxEndToEndTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.comfy_sim = _FakeComfyServer()
        cls.comfy_sim.server.start()
        cls.jupyter = _FakeKernelHarness(cls.comfy_sim.server.port)
        cls.jupyter.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.jupyter.server.stop()
        cls.comfy_sim.server.stop()

    def setUp(self):
        self.comfy_sim.hits.clear()
        self.jupyter.wire_frames.clear()
        self.jupyter.deleted_kernels.clear()
        self.jupyter.drop_next_http_op = None
        self.runtime = _FakeRuntime(self.jupyter.server.port)
        self.comfy = Comfy(self.runtime)

    async def asyncTearDown(self):
        await self.comfy.close(delete_remote=False)

    @staticmethod
    def _make_request(method: str, path: str, *, query: str = '', headers: dict | None = None, body: bytes = b'') -> StarletteRequest:
        raw_headers = [(k.lower().encode('latin1'), v.encode('latin1')) for k, v in (headers or {}).items()]
        scope = {
            'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
            'method': method, 'scheme': 'http', 'path': '/comfy/' + path.lstrip('/'),
            'query_string': query.encode('latin1'), 'headers': raw_headers,
        }
        sent = False
        async def _receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return {'type': 'http.disconnect'}
        return StarletteRequest(scope, _receive)

    async def test_http_gzip_concurrent_fanout_and_port_guard(self):
        await self.comfy.mux.ensure_ready()
        t0 = time.monotonic()
        resps = await asyncio.gather(*(self.comfy.raw_request('GET', '/slow') for _ in range(8)))
        self.assertTrue(all(r['status'] == 200 for r in resps))
        self.assertLess(time.monotonic() - t0, 0.85)

        self.jupyter.wire_frames.clear()
        full_obj = await self.comfy.request('GET', '/object_info')
        self.assertIn('LoadImage', full_obj)
        self.assertTrue(any(m.get('encoding') == 'gzip' for m, _ in self.jupyter.wire_frames if m.get('op') == 'http_resp'))

        subset = await self.comfy.object_info_for(['LoadImage', 'KSampler', 'MissingNode'])
        self.assertEqual(sorted(subset.keys()), ['KSampler', 'LoadImage'])

        with self.assertRaises(AdapterError):
            await self.comfy.mux.http_request('GET', '/system_stats', port=9999)

    async def test_large_binary_streaming_upload_and_download_zero_tmp_files(self):
        before_tmp = {f for f in os.listdir(tempfile.gettempdir()) if f.startswith('drawing_')}
        upload_payload = os.urandom(5 * 1024 * 1024 + 321000)
        expected_sha = hashlib.sha256(upload_payload).hexdigest()

        up_resp = await self.comfy.raw_request('POST', '/upload/image', data=upload_payload, headers={'Content-Type': 'application/octet-stream'})
        self.assertEqual(up_resp['status'], 200)
        body_json = json.loads(up_resp['body'].decode('utf-8'))
        self.assertEqual((body_json['size'], body_json['sha256']), (len(upload_payload), expected_sha))
        self.assertGreater(self.runtime.touch_count, 0)

        dl_resp = await self.comfy.raw_request('GET', '/download/large.bin')
        self.assertEqual(dl_resp['status'], 200)
        self.assertEqual(hashlib.sha256(dl_resp['body']).hexdigest(), self.comfy_sim.large_blob_sha256)
        self.assertEqual(before_tmp, {f for f in os.listdir(tempfile.gettempdir()) if f.startswith('drawing_')})

    async def test_active_ports(self):
        self.assertEqual(await self.comfy.active_ports((8188, 8189)), [8188])

    async def test_websocket_bidirectional_text_and_binary(self):
        sock = await self.comfy.mux.open_ws('mode=echo')
        try:
            t0 = time.monotonic()
            await sock.send_text('hello-mux')
            self.assertEqual(await asyncio.wait_for(sock.receive(), timeout=2.0), ('text', 'echo:hello-mux'))
            self.assertLess(time.monotonic() - t0, 0.5)
            await sock.send_bytes(b'\xde\xad\xbe\xef')
            self.assertEqual(await asyncio.wait_for(sock.receive(), timeout=2.0), ('bytes', b'bin:\xde\xad\xbe\xef'))
        finally:
            await sock.close()

    async def test_execution_event_filtering_and_poll_task_state(self):
        client_id = 'exec-test-client'
        await self.comfy.open_execution(client_id)
        try:
            events, deadline = [], time.monotonic() + 3.0
            while len(events) < 3 and time.monotonic() < deadline:
                events.extend(await self.comfy.poll_execution(client_id))
                if len(events) < 3:
                    await asyncio.sleep(0.05)
            self.assertEqual([ev.get('type') for ev in events], ['execution_start', 'progress', 'execution_success'])
            state = await self.comfy.poll_task_state(client_id, 'pid-running')
            self.assertEqual(state['history']['pid-running']['outputs']['9']['images'][0]['filename'], 'out.png')
            self.assertEqual(state['queue'], {})
        finally:
            await self.comfy.close_execution(client_id)

    async def test_static_asset_cache_rewrite_etag_invalidation_and_lru(self):
        r1 = await self.comfy.proxy('', self._make_request('GET', ''))
        self.assertIn(b'<base href="/comfy/">', r1.body)
        self.assertEqual(self.comfy_sim.hits.get('/'), 1)

        a1 = await self.comfy.proxy('assets/index-deadbeef.js', self._make_request('GET', 'assets/index-deadbeef.js'))
        a2 = await self.comfy.proxy('assets/index-deadbeef.js', self._make_request('GET', 'assets/index-deadbeef.js'))
        self.assertEqual((a1.status_code, a2.body, self.comfy_sim.hits.get('/assets/index-deadbeef.js')), (200, a1.body, 1))
        self.assertIn('immutable', a1.headers.get('cache-control', ''))

        a304 = await self.comfy.proxy('assets/index-deadbeef.js', self._make_request('GET', 'assets/index-deadbeef.js', headers={'If-None-Match': '"v1-deadbeef"'}))
        self.assertEqual((a304.status_code, a304.body, self.comfy_sim.hits.get('/assets/index-deadbeef.js')), (304, b'', 1))

        await self.comfy.proxy('api/extensions', self._make_request('GET', 'api/extensions'))
        await self.comfy.proxy('api/extensions', self._make_request('GET', 'api/extensions'))
        self.assertEqual(self.comfy_sim.hits.get('/api/extensions'), 2)

        e1 = await self.comfy.proxy('extensions/core/index.js', self._make_request('GET', 'extensions/core/index.js'))
        e2 = await self.comfy.proxy('extensions/core/index.js', self._make_request('GET', 'extensions/core/index.js'))
        self.assertEqual((e1.body, self.comfy_sim.hits.get('/extensions/core/index.js')), (e2.body, 1))
        self.assertEqual(e1.headers.get('cache-control'), 'no-cache')
        self.comfy.clear_asset_cache()
        await self.comfy.proxy('extensions/core/index.js', self._make_request('GET', 'extensions/core/index.js'))
        self.assertEqual(self.comfy_sim.hits.get('/extensions/core/index.js'), 2)

        tiny = _StaticAssetCache(max_bytes=16)
        tiny.put('ep', 8188, '/a', {}, b'1234567890', immutable=True)
        tiny.put('ep', 8188, '/b', {}, b'abcdefghij', immutable=True)
        self.assertIsNone(tiny.get('ep', 8188, '/a'))
        self.assertIsNotNone(tiny.get('ep', 8188, '/b'))

    async def test_reconnect_get_retry_post_no_retry_and_cleanup(self):
        await self.comfy.mux.ensure_ready()
        self.assertNotEqual(self.runtime.handle['comfy_mux_kernel_id'], 'main-kernel-id')

        self.jupyter.drop_next_http_op = 'http_req'
        self.assertEqual((await self.comfy.raw_request('GET', '/system_stats'))['status'], 200)
        self.assertGreaterEqual(self.jupyter.cleanup_count, 1)

        self.jupyter.drop_next_http_op = 'http_req'
        with self.assertRaises(MuxDisconnectedError):
            await self.comfy.raw_request('POST', '/upload/image', data=b'once-only')

        await self.comfy.proxy('assets/index-deadbeef.js', self._make_request('GET', 'assets/index-deadbeef.js'))
        hits_before = self.comfy_sim.hits['/assets/index-deadbeef.js']
        self.runtime.handle['endpoint'] = 'gpu-a100-test-2'
        self.runtime.handle.pop('comfy_mux_kernel_id', None)
        await self.comfy.proxy('assets/index-deadbeef.js', self._make_request('GET', 'assets/index-deadbeef.js'))
        self.assertEqual(self.comfy_sim.hits['/assets/index-deadbeef.js'], hits_before + 1)

        mux_kid = self.runtime.handle['comfy_mux_kernel_id']
        await self.comfy.close(delete_remote=True)
        self.assertIn(mux_kid, self.jupyter.deleted_kernels)
        self.assertIsNone(self.runtime.handle.get('comfy_mux_kernel_id'))
        self.assertEqual(self.runtime.handle['kernel_id'], 'main-kernel-id')


if __name__ == '__main__':
    unittest.main()
