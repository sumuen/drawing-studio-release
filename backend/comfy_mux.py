"""Dedicated Colab Jupyter binary comm multiplexer for ComfyUI HTTP & WebSocket."""
from __future__ import annotations

import asyncio
import gzip
import json as jsonlib
import logging
import struct
import uuid
from datetime import datetime, timezone
from urllib.parse import quote, urlencode

import httpx
from websockets.asyncio.client import connect as ws_connect

from .comfy_static_cache import FRONTEND_BUNDLE_KERNEL_CODE
from .runtime import AdapterError

log = logging.getLogger(__name__)
ALLOWED_PORTS = (8188, 8189, 8190, 8191)
MUX_COMM_TARGET = 'drawing.comfy.mux'
# Colab's Tornado/Jupyter WS caps single frames near ~10 MiB; 2 MiB raw binary chunks avoid Base64 bloat.
MUX_CHUNK_BYTES = 2 * 1024 * 1024


class MuxDisconnectedError(AdapterError):
    pass


def _proxy_auth(token: str) -> tuple[dict[str, str], dict[str, str]]:
    return (
        {'colab-runtime-proxy-token': token, 'authuser': '0'},
        {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token},
    )


def pack_jupyter_frame(message: dict, buffers=()) -> bytes:
    body = jsonlib.dumps(message).encode('utf-8')
    if not buffers:
        # Colab's Tornado Jupyter server rejects nbufs == 1 frames; mirror Runtime.pack's 2-offset sentinel.
        return struct.pack('>III', 2, 12, 12 + len(body)) + body
    parts = [body, *(bytes(b) for b in buffers)]
    count = len(parts)
    offset = 4 * (count + 1)
    offsets = []
    for part in parts:
        offsets.append(offset)
        offset += len(part)
    return struct.pack('>' + 'I' * (count + 1), count, *offsets) + b''.join(parts)


def unpack_jupyter_frame(raw) -> tuple[dict, list[bytes]]:
    if isinstance(raw, str):
        return jsonlib.loads(raw), []
    if len(raw) < 8:
        raise AdapterError('无效Jupyter帧')
    count = int.from_bytes(raw[:4], 'big')
    if not 1 <= count <= (len(raw) - 4) // 4:
        raise AdapterError('无效Jupyter帧偏移')
    offsets = struct.unpack('>' + 'I' * count, raw[4:4 * (count + 1)])
    if offsets[0] < 4 * (count + 1) or list(offsets) != sorted(offsets) or offsets[-1] > len(raw):
        raise AdapterError('无效Jupyter帧范围')
    meta_end = offsets[1] if count > 1 else len(raw)
    meta = jsonlib.loads(raw[offsets[0]:meta_end])
    if count == 2 and offsets[1] == len(raw):
        return meta, []
    return meta, [
        bytes(raw[offsets[i]:(offsets[i + 1] if i + 1 < count else len(raw))])
        for i in range(1, count)
    ]


def _ws_is_open(ws) -> bool:
    if ws is None:
        return False
    state = getattr(ws, 'state', None)
    if state is not None:
        name = getattr(state, 'name', None)
        return name == 'OPEN' if name is not None else state == 1
    return (not bool(ws.closed)) if getattr(ws, 'closed', None) is not None else getattr(ws, 'close_code', None) is None


# Installed once into a dedicated Colab Jupyter kernel; multiplexes 16-worker concurrent HTTP,
# streaming binary bodies, and real-time push WebSockets over one persistent comm channel.
COMFY_MUX_KERNEL_CODE = '''
import concurrent.futures as _cf, gzip as _gzip, importlib as _importlib, importlib.metadata as _impmeta, json as _json, os as _os, tarfile as _tarfile, tempfile as _tempfile, threading as _threading
import requests as _requests, websocket as _websocket
from requests.adapters import HTTPAdapter as _HTTPAdapter

_MUX_ALLOWED_PORTS = (8188, 8189, 8190, 8191)
_MUX_CHUNK, _MUX_GZIP_MIN, _MUX_GZIP_MAX = 2 * 1024 * 1024, 1024, 32 * 1024 * 1024
_MUX_KEEP_HDRS = ('content-type', 'content-disposition', 'cache-control', 'etag', 'last-modified', 'location', 'content-range', 'accept-ranges')
_MUX_COMPRESSIBLE = ('text/', 'application/json', 'application/javascript', 'application/x-javascript', 'image/svg+xml', 'application/xml', 'application/wasm')
_MUX_EXEC_EVENTS = frozenset({'executing', 'progress', 'execution_start', 'execution_success', 'execution_error', 'execution_interrupted'})
_MUX_ACTIVE_CLEANUP = globals().get('_MUX_ACTIVE_CLEANUP')

def _mux_close_quietly(obj):
    if obj is not None:
        try: obj.close()
        except Exception: pass

def _on_comfy_mux_open(comm, open_msg):
    global _MUX_ACTIVE_CLEANUP
    # Tear down any abandoned comm session left behind by an abrupt WS disconnect before starting a fresh one.
    if callable(_MUX_ACTIVE_CLEANUP):
        try: _MUX_ACTIVE_CLEANUP()
        except Exception: pass
    send_lock, state_lock, closed = _threading.Lock(), _threading.Lock(), _threading.Event()
    pool = _cf.ThreadPoolExecutor(max_workers=16, thread_name_prefix='comfy-mux')
    session = _requests.Session()
    session.mount('http://', _HTTPAdapter(pool_connections=16, pool_maxsize=32))
    uploads, ws_conns, ws_cancelled = {}, {}, set()

    def _send(payload, bufs=()):
        with send_lock:
            if not closed.is_set(): comm.send(payload, buffers=list(bufs) if bufs else [])

    def _exec_http(rid, meta, req_body, close_body):
        try:
            port = int(meta.get('port') or 8188)
            if port not in _MUX_ALLOWED_PORTS: raise ValueError('invalid port')
            url = f'http://127.0.0.1:{port}/' + str(meta.get('path') or '').lstrip('/')
            hdrs_in = {'Accept-Encoding': 'identity', **(meta.get('headers') or {})}
            with session.request(meta['method'], url, params=meta.get('params'), data=req_body, headers=hdrs_in, timeout=meta.get('timeout', 120), allow_redirects=False, stream=True) as r:
                hdrs = {k: v for k, v in r.headers.items() if k.lower() in _MUX_KEEP_HDRS}
                ctype = next((v.lower() for k, v in hdrs.items() if k.lower() == 'content-type'), '')
                cl_raw = r.headers.get('content-length')
                cl = int(cl_raw) if cl_raw and cl_raw.isdigit() else None
                want_gzip = any(ctype.startswith(p) for p in _MUX_COMPRESSIBLE) and (cl is None or cl <= _MUX_GZIP_MAX)
                first = [True]
                def _emit(chunk, *, enc='identity', eof=False):
                    bufs = (chunk,) if chunk else ()
                    if first[0]:
                        _send({'op': 'http_resp', 'id': rid, 'status': r.status_code, 'headers': hdrs, 'encoding': enc, 'eof': eof}, bufs)
                        first[0] = False
                    else:
                        _send({'op': 'http_resp_chunk', 'id': rid, 'eof': eof}, bufs)
                buf = bytearray()
                for piece in r.iter_content(chunk_size=262144):
                    if not piece: continue
                    buf.extend(piece)
                    if want_gzip and len(buf) <= _MUX_GZIP_MAX: continue
                    want_gzip = False
                    while len(buf) >= _MUX_CHUNK:
                        _emit(bytes(buf[:_MUX_CHUNK]))
                        del buf[:_MUX_CHUNK]
                raw, enc = bytes(buf), 'identity'
                if want_gzip and len(raw) >= _MUX_GZIP_MIN:
                    gz = _gzip.compress(raw, compresslevel=1)
                    if len(gz) < len(raw): raw, enc = gz, 'gzip'
                if not raw:
                    _emit(b'', enc=enc, eof=True)
                else:
                    for off in range(0, len(raw), _MUX_CHUNK):
                        part = raw[off:off + _MUX_CHUNK]
                        _emit(part, enc=enc, eof=(off + len(part) >= len(raw)))
        except Exception as exc:
            _send({'op': 'http_err', 'id': rid, 'error': f'{type(exc).__name__}: {exc}'})
        finally:
            if close_body: _mux_close_quietly(req_body)

    def _open_ws(wid, port, query, filter_exec):
        sock = None
        try:
            if port not in _MUX_ALLOWED_PORTS: raise ValueError('invalid port')
            sock = _websocket.create_connection(f'ws://127.0.0.1:{port}/ws' + ('?' + query if query else ''), timeout=10)
            sock.settimeout(1.0)
            entry = {'socket': sock, 'closed': False, 'filter_exec': bool(filter_exec), 'send_lock': _threading.Lock()}
            with state_lock:
                if closed.is_set() or wid in ws_cancelled:
                    ws_cancelled.discard(wid); _mux_close_quietly(sock); return
                ws_conns[wid] = entry
            _send({'op': 'ws_opened', 'id': wid})
            def _reader():
                try:
                    while not entry['closed'] and not closed.is_set():
                        try: opcode, frame = sock.recv_data(control_frame=True)
                        except _websocket.WebSocketTimeoutException: continue
                        if opcode == 8: break
                        if opcode == 1:
                            text = frame.decode('utf-8', 'replace') if isinstance(frame, bytes) else frame
                            if entry['filter_exec']:
                                try: ev = _json.loads(text)
                                except ValueError: continue
                                if not isinstance(ev, dict) or ev.get('type') not in _MUX_EXEC_EVENTS: continue
                            _send({'op': 'ws_msg', 'id': wid, 'kind': 'text', 'text': text})
                        elif opcode == 2 and not entry['filter_exec']:
                            _send({'op': 'ws_msg', 'id': wid, 'kind': 'bytes'}, (bytes(frame),))
                except Exception: pass
                finally:
                    entry['closed'] = True
                    with state_lock: ws_conns.pop(wid, None)
                    _mux_close_quietly(sock); _send({'op': 'ws_closed', 'id': wid})
            _threading.Thread(target=_reader, daemon=True).start()
        except Exception as exc:
            _mux_close_quietly(sock); _send({'op': 'ws_closed', 'id': wid, 'error': f'{type(exc).__name__}: {exc}'})

    def _check_ports(rid, ports):
        alive = []
        for p in (int(x) for x in ports):
            if p in _MUX_ALLOWED_PORTS:
                try:
                    if session.get(f'http://127.0.0.1:{p}/system_stats', timeout=2).status_code == 200: alive.append(p)
                except Exception: pass
        _send({'op': 'ports_resp', 'id': rid, 'ports': alive})
__FRONTEND_BUNDLE_HELPER__

    def _on_msg(msg):
        if closed.is_set(): return
        payload, bufs = (msg.get('content') or {}).get('data') or {}, msg.get('buffers') or []
        op = payload.get('op')
        if op == 'ping': _send({'op': 'pong', 'id': payload.get('id')})
        elif op == 'http_req': pool.submit(_exec_http, payload['id'], payload, bytes(bufs[0]) if bufs else None, False)
        elif op == 'http_req_start':
            with state_lock: uploads[payload['id']] = {'meta': payload, 'file': _tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024), 'size': 0}
        elif op == 'http_req_chunk':
            with state_lock: upload = uploads.get(payload['id'])
            if upload is not None and bufs:
                chunk = bytes(bufs[0]); upload['file'].write(chunk); upload['size'] += len(chunk)
        elif op == 'http_req_end':
            with state_lock: upload = uploads.pop(payload['id'], None)
            if upload is not None:
                upload['file'].seek(0)
                meta = {**upload['meta'], 'headers': {'Content-Length': str(upload['size']), **(upload['meta'].get('headers') or {})}}
                pool.submit(_exec_http, payload['id'], meta, upload['file'], True)
        elif op == 'http_req_abort':
            with state_lock: upload = uploads.pop(payload['id'], None)
            if upload is not None: _mux_close_quietly(upload['file'])
        elif op == 'ws_open':
            pool.submit(_open_ws, payload['id'], int(payload.get('port') or 8188), str(payload.get('query') or ''), bool(payload.get('filter_exec')))
        elif op == 'ws_send':
            with state_lock: entry = ws_conns.get(payload['id'])
            if entry and not entry['closed']:
                try:
                    with entry['send_lock']:
                        if payload.get('kind') == 'bytes': entry['socket'].send_binary(bytes(bufs[0]) if bufs else b'')
                        else: entry['socket'].send(str(payload.get('text') or ''))
                except Exception:
                    entry['closed'] = True; _mux_close_quietly(entry['socket'])
        elif op == 'ws_close':
            wid = payload['id']
            with state_lock:
                entry = ws_conns.pop(wid, None)
                if entry is None: ws_cancelled.add(wid)
            if entry is not None: entry['closed'] = True; _mux_close_quietly(entry['socket'])
        elif op == 'active_ports': pool.submit(_check_ports, payload['id'], payload.get('ports') or [8188])
        elif op == 'frontend_bundle': pool.submit(_pack_frontend_bundle, payload['id'], payload.get('known_version'))

    def _cleanup(_msg=None):
        if closed.is_set(): return
        closed.set()
        with state_lock:
            conns, ups = list(ws_conns.values()), list(uploads.values())
            ws_conns.clear(); uploads.clear()
        for entry in conns: entry['closed'] = True; _mux_close_quietly(entry['socket'])
        for upload in ups: _mux_close_quietly(upload['file'])
        _mux_close_quietly(session); pool.shutdown(wait=False)

    _MUX_ACTIVE_CLEANUP = _cleanup
    comm.on_msg(_on_msg); comm.on_close(_cleanup)
    _send({'op': 'mux_ready', 'version': 1})

get_ipython().kernel.comm_manager.register_target('drawing.comfy.mux', _on_comfy_mux_open)
'''.replace(
    '__FRONTEND_BUNDLE_HELPER__',
    '\n'.join('    ' + ln if ln else '' for ln in FRONTEND_BUNDLE_KERNEL_CODE.strip().splitlines()),
)


class MuxWebSocket:
    def __init__(self, bridge: ComfyMuxBridge, wid: str, queue: asyncio.Queue):
        self._bridge, self.wid, self._queue, self.closed = bridge, wid, queue, False

    async def receive(self):
        event = await self._queue.get()
        if event is None: self.closed = True
        return event

    async def send_text(self, text: str):
        if not self.closed: await self._bridge._send_comm({'op': 'ws_send', 'id': self.wid, 'kind': 'text', 'text': text})

    async def send_bytes(self, payload: bytes):
        if not self.closed: await self._bridge._send_comm({'op': 'ws_send', 'id': self.wid, 'kind': 'bytes'}, (payload,))

    async def close(self):
        if self.closed: return
        self.closed = True
        self._bridge._ws_queues.pop(self.wid, None)
        try: await self._bridge._send_comm({'op': 'ws_close', 'id': self.wid})
        except Exception: pass


class ComfyMuxBridge:
    """Dedicated Jupyter kernel + persistent binary comm multiplexer for ComfyUI HTTP/WS."""

    def __init__(self, runtime, *, on_endpoint_change=None):
        self.runtime, self._on_endpoint_change = runtime, on_endpoint_change
        self._connect_lock, self._send_lock = asyncio.Lock(), asyncio.Lock()
        self._endpoint = self._kernel_id = self._session_id = self._comm_id = None
        self._ws = self._reader_task = self._prewarm_task = None
        self._pending_http: dict[str, dict] = {}
        self._pending_ports: dict[str, asyncio.Future] = {}
        self._pending_bundle: dict[str, dict] = {}
        self._pending_ws_open: dict[str, asyncio.Future] = {}
        self._ws_queues: dict[str, asyncio.Queue] = {}

    def schedule_prewarm(self):
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        async def _prewarm():
            try: await self.ensure_ready()
            except Exception as exc: log.debug('ComfyMuxBridge prewarm skipped: %s', exc)
        self._prewarm_task = asyncio.create_task(_prewarm())

    def _is_connected(self) -> bool:
        return bool(self._comm_id and _ws_is_open(self._ws) and self._reader_task is not None and not self._reader_task.done())

    def _make_envelope(self, msg_type: str, channel: str, content: dict) -> dict:
        hdr = {'msg_id': uuid.uuid4().hex, 'session': self._session_id or uuid.uuid4().hex, 'username': 'drawing-studio', 'date': datetime.now(timezone.utc).isoformat(), 'msg_type': msg_type, 'version': '5.3'}
        return {'header': hdr, 'parent_header': {}, 'metadata': {}, 'channel': channel, 'content': content}

    async def _send_comm(self, payload: dict, buffers=()):
        ws, comm_id = self._ws, self._comm_id
        if not comm_id or not _ws_is_open(ws):
            raise MuxDisconnectedError('ComfyUI多路复用通道已断开')
        frame = pack_jupyter_frame(self._make_envelope('comm_msg', 'shell', {'comm_id': comm_id, 'data': payload}), buffers)
        try:
            async with self._send_lock: await ws.send(frame)
        except Exception as exc:
            await self._drop_connection(f'ComfyUI通道写入失败（{type(exc).__name__}）')
            raise MuxDisconnectedError('ComfyUI多路复用通道写入失败') from None

    async def _drop_connection(self, reason: str):
        ws, reader = self._ws, self._reader_task
        self._ws = self._comm_id = self._reader_task = None
        if reader is not None and reader is not asyncio.current_task() and not reader.done():
            reader.cancel()
        if ws is not None:
            try: await ws.close()
            except Exception: pass
        err = MuxDisconnectedError(reason)
        futs = [p['future'] for p in self._pending_http.values()] + [p['future'] for p in self._pending_bundle.values()] + list(self._pending_ports.values()) + list(self._pending_ws_open.values())
        self._pending_http.clear(); self._pending_bundle.clear(); self._pending_ports.clear(); self._pending_ws_open.clear()
        for fut in futs:
            if not fut.done(): fut.set_exception(err)
        for q in list(self._ws_queues.values()): q.put_nowait(None)
        self._ws_queues.clear()

    async def _ensure_mux_kernel(self, url: str, params: dict, headers: dict) -> str:
        main_kid = (self.runtime.handle or {}).get('kernel_id')
        candidate = self._kernel_id or (self.runtime.handle or {}).get('comfy_mux_kernel_id')
        if candidate == main_kid: candidate = None
        async with httpx.AsyncClient(timeout=20) as client:
            if candidate:
                r = await client.get(url + '/api/kernels/' + quote(candidate, safe=''), params=params, headers=headers)
                if r.status_code == 200: return candidate
            r = await client.post(url + '/api/kernels', json={'name': 'python3'}, params=params, headers=headers)
            if r.status_code not in (200, 201):
                raise AdapterError(f'创建ComfyUI多路复用内核失败（HTTP {r.status_code}）')
            kid = r.json()['id']
        if hasattr(self.runtime, '_save'): self.runtime._save(comfy_mux_kernel_id=kid)
        return kid

    async def _handshake_comm(self, ws) -> str:
        exec_env = self._make_envelope('execute_request', 'shell', {'code': COMFY_MUX_KERNEL_CODE, 'silent': True, 'store_history': False, 'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True})
        exec_id = exec_env['header']['msg_id']
        await ws.send(pack_jupyter_frame(exec_env))
        replied = idle = False
        async with asyncio.timeout(25):
            async for raw in ws:
                msg, _ = unpack_jupyter_frame(raw)
                if (msg.get('parent_header') or {}).get('msg_id') != exec_id: continue
                mtype, content = (msg.get('header') or {}).get('msg_type'), msg.get('content') or {}
                if mtype == 'error': raise AdapterError('ComfyUI多路复用内核初始化失败：' + str(content.get('ename') or 'Error'))
                if mtype == 'execute_reply':
                    if content.get('status') != 'ok': raise AdapterError('ComfyUI多路复用内核初始化异常')
                    replied = True
                elif mtype == 'status' and content.get('execution_state') == 'idle':
                    idle = True
                if replied and idle: break
        comm_id = uuid.uuid4().hex
        await ws.send(pack_jupyter_frame(self._make_envelope('comm_open', 'shell', {'comm_id': comm_id, 'target_name': MUX_COMM_TARGET, 'data': {}})))
        async with asyncio.timeout(15):
            async for raw in ws:
                msg, _ = unpack_jupyter_frame(raw)
                mtype, content = (msg.get('header') or {}).get('msg_type'), msg.get('content') or {}
                if content.get('comm_id') != comm_id: continue
                if mtype == 'comm_msg' and (content.get('data') or {}).get('op') == 'mux_ready': return comm_id
                if mtype == 'comm_close': raise AdapterError('ComfyUI多路复用通道握手被远端拒绝')
        raise AdapterError('ComfyUI多路复用通道未就绪')

    async def ensure_ready(self):
        endpoint = (self.runtime.handle or {}).get('endpoint')
        if self._is_connected() and not (self._endpoint and endpoint and self._endpoint != endpoint):
            return
        async with self._connect_lock:
            endpoint = (self.runtime.handle or {}).get('endpoint')
            if self._endpoint and endpoint and self._endpoint != endpoint:
                await self._drop_connection('GPU实例已切换')
                self._kernel_id = None
                if callable(self._on_endpoint_change): self._on_endpoint_change()
            if self._is_connected(): return
            url, token = await self.runtime._connection()
            params, headers = _proxy_auth(token)
            kid, session_id = await self._ensure_mux_kernel(url, params, headers), uuid.uuid4().hex
            ws_url = url.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1) + '/api/kernels/' + quote(kid, safe='') + '/channels?' + urlencode({**params, 'session_id': session_id})
            ws = await ws_connect(ws_url, additional_headers=headers, open_timeout=25, max_size=None, ping_interval=20, ping_timeout=20)
            try:
                self._session_id = session_id
                comm_id = await self._handshake_comm(ws)
                self._endpoint, self._kernel_id, self._comm_id, self._ws = endpoint, kid, comm_id, ws
                self._reader_task = asyncio.create_task(self._reader_loop(ws, comm_id))
            except BaseException:
                try: await ws.close()
                except Exception: pass
                raise

    async def _reader_loop(self, ws, comm_id: str):
        reason = 'ComfyUI多路复用连接已关闭'
        try:
            async for raw in ws:
                msg, bufs = unpack_jupyter_frame(raw)
                mtype, content = (msg.get('header') or {}).get('msg_type'), msg.get('content') or {}
                if content.get('comm_id') != comm_id: continue
                if mtype == 'comm_close':
                    reason = 'ComfyUI远端多路复用通道已关闭'; break
                if mtype != 'comm_msg': continue
                payload = content.get('data') or {}
                op = payload.get('op')
                if op in ('http_resp', 'http_resp_chunk'):
                    pending = self._pending_http.get(payload['id'])
                    if pending is None: continue
                    if op == 'http_resp':
                        pending.update(status=int(payload['status']), headers=payload.get('headers') or {}, encoding=payload.get('encoding') or 'identity')
                    if bufs: pending['chunks'].append(bufs[0])
                    if payload.get('eof'): self._finish_http(self._pending_http.pop(payload['id']))
                elif op == 'http_err':
                    pending = self._pending_http.pop(payload['id'], None)
                    if pending and not pending['future'].done():
                        pending['future'].set_exception(AdapterError('ComfyUI代理请求失败：' + str(payload.get('error') or 'Error')))
                elif op == 'ports_resp':
                    fut = self._pending_ports.pop(payload['id'], None)
                    if fut and not fut.done(): fut.set_result([int(p) for p in (payload.get('ports') or [])])
                elif op in ('bundle_resp', 'bundle_resp_chunk'):
                    pending = self._pending_bundle.get(payload['id'])
                    if pending is None: continue
                    if op == 'bundle_resp': pending.update(status=payload.get('status') or 'ok', version=str(payload.get('version') or ''))
                    if bufs: pending['chunks'].append(bufs[0])
                    if payload.get('eof'):
                        done = self._pending_bundle.pop(payload['id'])
                        if not done['future'].done():
                            done['future'].set_result({'status': done['status'], 'version': done['version'], 'archive': b''.join(done['chunks'])})
                elif op == 'bundle_err':
                    pending = self._pending_bundle.pop(payload['id'], None)
                    if pending and not pending['future'].done():
                        pending['future'].set_exception(AdapterError('ComfyUI前端静态包拉取失败：' + str(payload.get('error') or 'Error')))
                elif op == 'ws_opened':
                    fut = self._pending_ws_open.pop(payload['id'], None)
                    if fut and not fut.done(): fut.set_result(True)
                elif op == 'ws_msg':
                    q = self._ws_queues.get(payload['id'])
                    if q is not None:
                        q.put_nowait(('bytes', bufs[0] if bufs else b'') if payload.get('kind') == 'bytes' else ('text', str(payload.get('text') or '')))
                elif op == 'ws_closed':
                    wid = payload['id']
                    fut = self._pending_ws_open.pop(wid, None)
                    if fut and not fut.done(): fut.set_exception(AdapterError('ComfyUI WebSocket连接失败：' + str(payload.get('error') or 'closed')))
                    q = self._ws_queues.pop(wid, None)
                    if q is not None: q.put_nowait(None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = f'ComfyUI多路复用通道异常（{type(exc).__name__}）'
        finally:
            if self._ws is ws: await self._drop_connection(reason)

    @staticmethod
    def _finish_http(pending: dict):
        fut = pending['future']
        if fut.done(): return
        body = b''.join(pending['chunks'])
        if pending.get('encoding') == 'gzip' and body:
            try: body = gzip.decompress(body)
            except OSError as exc:
                fut.set_exception(AdapterError(f'ComfyUI响应解压失败：{exc}')); return
        fut.set_result({'status': pending['status'], 'headers': pending['headers'], 'body': body})

    async def http_request(self, method: str, path: str, *, port: int = 8188, params=None, data: bytes | None = None, headers=None, timeout: float = 120) -> dict:
        method_up, can_retry = method.upper(), method.upper() in {'GET', 'HEAD', 'OPTIONS'}
        for attempt in range(2):
            await self.ensure_ready()
            rid, fut = uuid.uuid4().hex, asyncio.get_running_loop().create_future()
            self._pending_http[rid] = {'future': fut, 'chunks': [], 'status': 500, 'headers': {}, 'encoding': 'identity'}
            meta = {'id': rid, 'port': port, 'method': method_up, 'path': path, 'params': params, 'headers': headers or {}, 'timeout': timeout}
            try:
                if data is not None and len(data) > MUX_CHUNK_BYTES:
                    await self._send_comm({'op': 'http_req_start', **meta})
                    try:
                        for off in range(0, len(data), MUX_CHUNK_BYTES):
                            touch = getattr(self.runtime, 'touch_activity', None)
                            if callable(touch): touch(persist=False)
                            await self._send_comm({'op': 'http_req_chunk', 'id': rid}, (data[off:off + MUX_CHUNK_BYTES],))
                        await self._send_comm({'op': 'http_req_end', 'id': rid})
                    except BaseException:
                        try: await self._send_comm({'op': 'http_req_abort', 'id': rid})
                        except Exception: pass
                        raise
                else:
                    await self._send_comm({'op': 'http_req', **meta}, (data,) if data else ())
                async with asyncio.timeout(timeout + 30):
                    return await fut
            except BaseException as exc:
                self._pending_http.pop(rid, None)
                if isinstance(exc, MuxDisconnectedError) and can_retry and attempt == 0: continue
                if isinstance(exc, TimeoutError): raise AdapterError('ComfyUI代理请求超时') from None
                raise
        raise AdapterError('ComfyUI代理请求失败')

    async def fetch_frontend_bundle(self, known_version: str | None = None, *, timeout: float = 90) -> dict:
        for attempt in range(2):
            await self.ensure_ready()
            rid, fut = uuid.uuid4().hex, asyncio.get_running_loop().create_future()
            self._pending_bundle[rid] = {'future': fut, 'chunks': [], 'status': 'ok', 'version': ''}
            try:
                await self._send_comm({'op': 'frontend_bundle', 'id': rid, 'known_version': known_version})
                async with asyncio.timeout(timeout): return await fut
            except BaseException as exc:
                self._pending_bundle.pop(rid, None)
                if isinstance(exc, MuxDisconnectedError) and attempt == 0: continue
                if isinstance(exc, TimeoutError): raise AdapterError('ComfyUI前端静态包拉取超时') from None
                raise
        raise AdapterError('ComfyUI前端静态包拉取失败')

    async def active_ports(self, ports=(8188, 8189), timeout: float = 15) -> list[int]:
        for attempt in range(2):
            await self.ensure_ready()
            rid, fut = uuid.uuid4().hex, asyncio.get_running_loop().create_future()
            self._pending_ports[rid] = fut
            try:
                await self._send_comm({'op': 'active_ports', 'id': rid, 'ports': list(ports)})
                async with asyncio.timeout(timeout): return await fut
            except BaseException as exc:
                self._pending_ports.pop(rid, None)
                if isinstance(exc, MuxDisconnectedError) and attempt == 0: continue
                if isinstance(exc, TimeoutError): raise AdapterError('ComfyUI端口探测超时') from None
                raise
        return []

    async def open_ws(self, query: str = '', *, port: int = 8188, filter_exec: bool = False, timeout: float = 20) -> MuxWebSocket:
        for attempt in range(2):
            await self.ensure_ready()
            wid, queue, fut = uuid.uuid4().hex, asyncio.Queue(), asyncio.get_running_loop().create_future()
            self._ws_queues[wid], self._pending_ws_open[wid] = queue, fut
            try:
                await self._send_comm({'op': 'ws_open', 'id': wid, 'port': port, 'query': query, 'filter_exec': filter_exec})
                async with asyncio.timeout(timeout): await fut
                return MuxWebSocket(self, wid, queue)
            except BaseException as exc:
                self._pending_ws_open.pop(wid, None); self._ws_queues.pop(wid, None)
                try: await self._send_comm({'op': 'ws_close', 'id': wid})
                except Exception: pass
                if isinstance(exc, MuxDisconnectedError) and attempt == 0: continue
                if isinstance(exc, TimeoutError): raise AdapterError('ComfyUI WebSocket连接超时') from None
                raise
        raise AdapterError('ComfyUI WebSocket连接失败')

    async def close(self, *, delete_remote: bool = False):
        if self._prewarm_task is not None and not self._prewarm_task.done(): self._prewarm_task.cancel()
        self._prewarm_task = None
        ws, comm_id, kid = self._ws, self._comm_id, self._kernel_id
        if ws is not None and comm_id and _ws_is_open(ws):
            try:
                async with self._send_lock:
                    await ws.send(pack_jupyter_frame(self._make_envelope('comm_close', 'shell', {'comm_id': comm_id, 'data': {}})))
            except Exception: pass
        await self._drop_connection('ComfyUI多路复用通道已关闭')
        if delete_remote and kid and kid != (self.runtime.handle or {}).get('kernel_id'):
            try:
                url, token = await self.runtime._connection()
                params, headers = _proxy_auth(token)
                async with httpx.AsyncClient(timeout=5) as client:
                    await client.delete(url + '/api/kernels/' + quote(kid, safe=''), params=params, headers=headers)
            except Exception: pass
            if hasattr(self.runtime, '_save') and (self.runtime.handle or {}).get('comfy_mux_kernel_id') == kid:
                self.runtime._save(comfy_mux_kernel_id=None)
        self._kernel_id = self._endpoint = None
