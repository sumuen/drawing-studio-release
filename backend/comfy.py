"""ComfyUI HTTP, files and native WebSocket via the dedicated binary comm mux."""
from __future__ import annotations

import asyncio
import base64
import collections
import inspect
import json as jsonlib
import logging
import re
import time
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode, urlsplit

import httpx

from .comfy_mux import ALLOWED_PORTS, ComfyMuxBridge
from .comfy_static_cache import FrontendBundleCache
from .runtime import AdapterError
from .drive import file_id, KINDS

log = logging.getLogger(__name__)
PREFIX = 'DRAWING_RESULT:'
COMFY = '/content/DrawingStudio/ComfyUI'
STATIC_CACHE_MAX_BYTES = 96 * 1024 * 1024
STATIC_CACHE_MAX_ENTRY_BYTES = 8 * 1024 * 1024
STATIC_CACHE_REVALIDATE_TTL = 300.0
_STATIC_EXTENSIONS = frozenset({
    '.js', '.mjs', '.css', '.woff', '.woff2', '.ttf', '.eot', '.svg', '.ico', '.wasm', '.map',
    '.webp', '.png', '.jpg', '.jpeg', '.gif', '.avif',
})
_SUBGRAPH_HASH_RE = re.compile(r'^api/global_subgraphs/[0-9a-f]{64}$')
_DYNAMIC_API_PREFIXES = (
    'api/', 'object_info', 'prompt', 'history', 'queue', 'system_stats',
    'view', 'viewvideo', 'upload', 'embeddings', 'userdata', 'users',
    'interrupt', 'free', 'models', 'internal',
)


class SyncPollTimeoutError(AdapterError):
    pass


class _StaticAssetCache:
    """Bounded local LRU cache for static ComfyUI frontend assets (scoped by runtime endpoint)."""

    def __init__(self, max_bytes: int = STATIC_CACHE_MAX_BYTES, revalidate_ttl: float = STATIC_CACHE_REVALIDATE_TTL):
        self._max_bytes = max_bytes
        self._revalidate_ttl = revalidate_ttl
        self._endpoint: str | None = None
        self._entries: collections.OrderedDict[tuple[int, str], dict] = collections.OrderedDict()
        self._total_bytes = 0

    @staticmethod
    def classify(path: str, response_headers: dict | None = None) -> tuple[bool, bool]:
        norm = path.lstrip('/')
        if not norm:
            return False, False
        # Subgraph definitions are content-addressed by SHA-256; index & templates are read-only metadata.
        if _SUBGRAPH_HASH_RE.fullmatch(norm):
            return True, True
        if norm in {'api/global_subgraphs', 'api/workflow_templates'} or norm.startswith('api/workflow_templates/'):
            return True, False
        if any(norm == p or norm.startswith(p) for p in _DYNAMIC_API_PREFIXES):
            return False, False
        cc = next((v.lower() for k, v in (response_headers or {}).items() if k.lower() == 'cache-control'), '')
        # ComfyUI's blanket JS middleware adds `Cache-Control: no-store` even to content-hashed Vite
        # bundles in /assets/ and static /extensions/*.js. Cache them per-endpoint (cleared on restart).
        if norm.startswith('assets/') or 'immutable' in cc:
            return True, True
        if norm.startswith(('extensions/', 'scripts/', 'lib/', 'templates/')):
            return True, False
        if PurePosixPath(norm).suffix.lower() in _STATIC_EXTENSIONS:
            return True, False
        return False, False

    def clear(self):
        self._entries.clear()
        self._total_bytes = 0

    def _sync_endpoint(self, endpoint: str | None):
        if endpoint != self._endpoint:
            self.clear()
            self._endpoint = endpoint

    def get(self, endpoint: str | None, port: int, cache_key: str) -> dict | None:
        self._sync_endpoint(endpoint)
        entry = self._entries.get((port, cache_key))
        if entry is None:
            return None
        if not entry['immutable'] and (time.monotonic() - entry['stored_at']) > self._revalidate_ttl:
            self._total_bytes -= len(entry['body'])
            self._entries.pop((port, cache_key), None)
            return None
        self._entries.move_to_end((port, cache_key))
        return entry

    def put(self, endpoint: str | None, port: int, cache_key: str, headers: dict, body: bytes, *, immutable: bool):
        self._sync_endpoint(endpoint)
        if len(body) > STATIC_CACHE_MAX_ENTRY_BYTES or len(body) > self._max_bytes:
            return
        key = (port, cache_key)
        prev = self._entries.pop(key, None)
        if prev is not None:
            self._total_bytes -= len(prev['body'])
        stored_headers = {k: v for k, v in headers.items() if k.lower() != 'cache-control'}
        if immutable:
            stored_headers['Cache-Control'] = 'public, max-age=31536000, immutable'
        else:
            orig_cc = next((v for k, v in headers.items() if k.lower() == 'cache-control'), '')
            stored_headers['Cache-Control'] = 'no-cache' if (not orig_cc or 'no-store' in orig_cc.lower()) else orig_cc
        self._entries[key] = {
            'headers': stored_headers,
            'body': body,
            'immutable': immutable,
            'stored_at': time.monotonic(),
        }
        self._total_bytes += len(body)
        while self._total_bytes > self._max_bytes and self._entries:
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= len(evicted['body'])

# Each worker and each control cell has its own globals; only jobs are shared.
SYNC_WORKER = '''
import time
class DownloadCancelled(Exception):
    pass
def run(_d, entry):
    def check():
        if entry['cancel'].is_set():
            raise DownloadCancelled('模型同步已取消，保留.part供重试')
        if time.monotonic() - entry['lease'] > 420:
            raise DownloadCancelled('模型同步控制连接中断，保留.part供重试')
    def update(**values):
        with entry['lock']:
            entry['progress'].update(values)
    try:
        check()
        import concurrent.futures as _cf, hashlib as _hashlib, json as _json, os as _os, requests as _requests, threading as _threading
        from pathlib import Path as _Path
        _p = _Path(_d['path'])
        _p.parent.mkdir(parents=True,exist_ok=True)
        _part = _p.with_name(_p.name+'.part')
        _marker = _p.with_name(_p.name+'.drive.json')
        _fingerprint = {k:_d.get(k) for k in ('file_id','size','modified_at','md5')}
        def _drawing_md5(p):
            h = _hashlib.md5()
            with p.open('rb') as f:
                while chunk := f.read(8*1024*1024):
                    check()
                    h.update(chunk)
            return h.hexdigest()
        _cached = _p.exists() and _marker.exists() and _json.loads(_marker.read_text(encoding='utf-8')) == _fingerprint
        if not _cached:
            _partmeta = _part.with_name(_part.name+'.json')
            _base_url = _d.get('download_url') or ('https://www.googleapis.com/drive/v3/files/'+str(_d['file_id']))
            _req_params = {} if _d.get('download_url') else {'alt':'media','supportsAllDrives':'true'}
            _total_size = int(_d.get('size') or 0)
            _concurrency = max(1, min(8, int(_d.get('concurrency') or 6)))
            _min_parallel = max(1024, int(_d.get('min_parallel_bytes') or (32*1024*1024)))
            _custom_seg = _d.get('segment_bytes')
            _meta_obj = None
            if _partmeta.exists():
                try:
                    _meta_obj = _json.loads(_partmeta.read_text(encoding='utf-8'))
                except Exception:
                    _meta_obj = None
            _segmented_done = False
            if _total_size >= _min_parallel and _concurrency > 1:
                if _custom_seg:
                    _seg_size = max(1024, int(_custom_seg))
                else:
                    _seg_size = min(32*1024*1024, max(4*1024*1024, (_total_size + _concurrency*4 - 1) // (_concurrency*4)))
                _completed = set()
                if (isinstance(_meta_obj, dict) and _meta_obj.get('version') == 2
                        and _meta_obj.get('fingerprint') == _fingerprint
                        and _meta_obj.get('mode') == 'segmented'
                        and int(_meta_obj.get('total_size') or 0) == _total_size
                        and int(_meta_obj.get('segment_size') or 0) > 0
                        and _part.exists() and _part.stat().st_size == _total_size):
                    _seg_size = int(_meta_obj['segment_size'])
                    _completed = set(int(_i) for _i in (_meta_obj.get('completed') or []))
                elif _meta_obj == _fingerprint and _part.exists():
                    _legacy_sz = _part.stat().st_size
                    if 0 < _legacy_sz <= _total_size:
                        _completed = set(range(min((_total_size + _seg_size - 1) // _seg_size, _legacy_sz // _seg_size)))
                else:
                    _part.unlink(missing_ok=True)
                _segments = [(_idx, _idx*_seg_size, min(_total_size, (_idx+1)*_seg_size)-1) for _idx in range((_total_size + _seg_size - 1)//_seg_size)]
                _completed = {_i for _i in _completed if 0 <= _i < len(_segments)}
                if _part.exists():
                    with _part.open('r+b') as _pf:
                        _pf.truncate(_total_size)
                else:
                    with _part.open('wb') as _pf:
                        _pf.truncate(_total_size)
                _state_lock = _threading.Lock()
                _meta_lock = _threading.Lock()
                _write_lock = _threading.Lock()
                _in_flight = {}
                _completed_bytes = [sum(_segments[_i][2] - _segments[_i][1] + 1 for _i in _completed)]
                _fallback_single = _threading.Event()
                _abort_err = [None]
                def _save_meta():
                    with _meta_lock:
                        with _state_lock:
                            _done_ids = sorted(_completed)
                        _tmp_meta = _partmeta.with_name(_partmeta.name+'.tmp')
                        _tmp_meta.write_text(_json.dumps({
                            'version': 2, 'fingerprint': _fingerprint, 'mode': 'segmented',
                            'segment_size': _seg_size, 'total_size': _total_size, 'completed': _done_ids
                        }), encoding='utf-8')
                        _tmp_meta.replace(_partmeta)
                _save_meta()
                update(stage='downloading', downloaded_bytes=_completed_bytes[0], total_bytes=_total_size)
                _pending = [_s for _s in _segments if _s[0] not in _completed]
                if _pending:
                    _use_pwrite = hasattr(_os, 'pwrite')
                    _fd = _os.open(str(_part), _os.O_RDWR) if _use_pwrite else None
                    _wf = None if _use_pwrite else _part.open('r+b')
                    def _write_at(_pos, _data):
                        if _use_pwrite:
                            _view = memoryview(_data)
                            _written = 0
                            while _written < len(_view):
                                _n = _os.pwrite(_fd, _view[_written:], _pos + _written)
                                if _n <= 0:
                                    raise RuntimeError('写入模型分段失败')
                                _written += _n
                        else:
                            with _write_lock:
                                _wf.seek(_pos)
                                _wf.write(_data)
                    def _fetch_seg(_seg):
                        _idx, _seg_start, _seg_end = _seg
                        _expected = _seg_end - _seg_start + 1
                        _pos = _seg_start
                        for _att in range(4):
                            check()
                            if _fallback_single.is_set() or _abort_err[0] is not None:
                                return
                            _hdrs = {'Authorization': 'Bearer '+_d['token'], 'Range': 'bytes='+str(_pos)+'-'+str(_seg_end)}
                            try:
                                with _requests.get(_base_url, params=_req_params, headers=_hdrs, stream=True, timeout=(30,180)) as _r:
                                    if _r.status_code == 200:
                                        _fallback_single.set()
                                        return
                                    if _r.status_code in (429, 500, 502, 503, 504):
                                        raise _requests.RequestException('Drive HTTP '+str(_r.status_code))
                                    if _r.status_code != 206:
                                        raise RuntimeError('Drive模型分段下载HTTP '+str(_r.status_code))
                                    if not _r.headers.get('content-range','').startswith('bytes '+str(_pos)+'-'):
                                        raise RuntimeError('Drive模型分段偏移不符')
                                    for _chunk in _r.iter_content(2*1024*1024):
                                        if not _chunk:
                                            continue
                                        check()
                                        if _fallback_single.is_set() or _abort_err[0] is not None:
                                            return
                                        _remain = (_seg_end + 1) - _pos
                                        if _remain <= 0:
                                            break
                                        if len(_chunk) > _remain:
                                            _chunk = _chunk[:_remain]
                                        _write_at(_pos, _chunk)
                                        _pos += len(_chunk)
                                        with _state_lock:
                                            _in_flight[_idx] = _pos - _seg_start
                                            _cur_bytes = _completed_bytes[0] + sum(_in_flight.values())
                                        update(downloaded_bytes=_cur_bytes)
                                if _pos - _seg_start >= _expected:
                                    with _state_lock:
                                        _in_flight.pop(_idx, None)
                                        _completed.add(_idx)
                                        _completed_bytes[0] += _expected
                                        _cur_bytes = _completed_bytes[0] + sum(_in_flight.values())
                                    update(downloaded_bytes=_cur_bytes)
                                    _save_meta()
                                    return
                            except _requests.RequestException:
                                check()
                                if _att == 3:
                                    raise RuntimeError('Drive模型分段下载中断，保留.part供重试')
                                time.sleep(0.5 * (_att + 1))
                            finally:
                                _hdrs.clear()
                        if _pos - _seg_start < _expected and not _fallback_single.is_set():
                            raise RuntimeError('Drive模型分段长度不足，保留.part供重试')
                    try:
                        with _cf.ThreadPoolExecutor(max_workers=min(_concurrency, len(_pending)), thread_name_prefix='ds-seg') as _pool:
                            _futs = [_pool.submit(_fetch_seg, _s) for _s in _pending]
                            for _fut in _cf.as_completed(_futs):
                                try:
                                    _fut.result()
                                except Exception as _exc:
                                    if _abort_err[0] is None:
                                        _abort_err[0] = _exc
                                    for _rem in _futs:
                                        _rem.cancel()
                                    raise
                    finally:
                        try:
                            _save_meta()
                        except Exception:
                            pass
                        if _fd is not None:
                            _os.close(_fd)
                        if _wf is not None:
                            _wf.close()
                    if _fallback_single.is_set():
                        _part.unlink(missing_ok=True)
                        _partmeta.write_text(_json.dumps(_fingerprint), encoding='utf-8')
                    else:
                        _segmented_done = True
                else:
                    _segmented_done = True
            if not _segmented_done:
                _legacy_valid = (_meta_obj == _fingerprint)
                if not _legacy_valid:
                    _part.unlink(missing_ok=True)
                _partmeta.write_text(_json.dumps(_fingerprint), encoding='utf-8')
                _written = _part.stat().st_size if _part.exists() else 0
                update(stage='downloading', downloaded_bytes=_written)
                for _attempt in range(4):
                    check()
                    _offset = _part.stat().st_size if _part.exists() else 0
                    if _total_size and _offset == _total_size:
                        break
                    _headers = {'Authorization':'Bearer '+_d['token']}
                    if _offset: _headers['Range'] = 'bytes='+str(_offset)+'-'
                    try:
                        with _requests.get(_base_url, params=_req_params, headers=_headers, stream=True, timeout=(30,180)) as _r:
                            if _r.status_code in (429, 500, 502, 503, 504):
                                raise _requests.RequestException('Drive HTTP '+str(_r.status_code))
                            if _r.status_code not in (200,206):
                                raise RuntimeError('Drive模型下载HTTP '+str(_r.status_code))
                            if _r.status_code == 206 and not _r.headers.get('content-range','').startswith('bytes '+str(_offset)+'-'):
                                raise RuntimeError('Drive模型断点偏移不符')
                            check()
                            if not _total_size:
                                try:
                                    total = int(_r.headers.get('content-range','').rsplit('/',1)[-1]) if _r.status_code == 206 else int(_r.headers.get('content-length') or 0)
                                    update(total_bytes=total)
                                except ValueError:
                                    pass
                            _mode = 'ab' if _r.status_code==206 and _offset else 'wb'
                            _written = _offset if _mode == 'ab' else 0
                            with _part.open(_mode) as _f:
                                update(downloaded_bytes=_written)
                                for _chunk in _r.iter_content(4*1024*1024):
                                    if not _chunk:
                                        continue
                                    check()
                                    _f.write(_chunk)
                                    _written += len(_chunk)
                                    update(downloaded_bytes=_written)
                                _f.flush()
                        if not _total_size or _part.stat().st_size == _total_size: break
                    except _requests.RequestException:
                        check()
                        if _attempt==3: raise RuntimeError('Drive模型下载中断，保留part')
            if _total_size and _part.stat().st_size != _total_size:
                raise RuntimeError('Drive模型文件大小不符')
            check()
            update(stage='verifying', downloaded_bytes=_part.stat().st_size)
            if _d.get('md5') and _drawing_md5(_part) != _d['md5']:
                _part.unlink(missing_ok=True)
                _partmeta.unlink(missing_ok=True)
                update(downloaded_bytes=0)
                raise RuntimeError('Drive模型校验和不符')
            check()
            _part.replace(_p)
            _marker.write_text(_json.dumps(_fingerprint), encoding='utf-8')
            _partmeta.unlink(missing_ok=True)
        check()
        update(stage='ready', downloaded_bytes=_p.stat().st_size, result={'path':_d['relative'],'cached':_cached})
    except DownloadCancelled as exc:
        update(stage='cancelled', error=str(exc))
    except Exception as exc:
        message = str(exc) if isinstance(exc, RuntimeError) else 'GPU模型同步失败（'+type(exc).__name__+'），保留已有.part供重试'
        update(stage='error', error=message)
    finally:
        _d.pop('token',None)
        if '_headers' in locals(): _headers.clear()
'''

SYNC_SUBPROCESS_BOOTSTRAP = '''
import json as _json, os as _os, sys as _sys, threading as _threading, time as _time
from pathlib import Path as _Path

_raw_payload = _sys.stdin.buffer.read().decode('utf-8')
_d = _json.loads(_raw_payload)
_status_file = _Path(_d.pop('status_file'))
_lease_file = _Path(_d.pop('lease_file'))
_cancel_file = _Path(_d.pop('cancel_file'))
_worker_source = _d.pop('worker_source')
_start_wall = _time.time()

class _CancelFlag:
    def __init__(self):
        self._ev = _threading.Event()
    def set(self):
        self._ev.set()
    def is_set(self):
        return self._ev.is_set() or _cancel_file.exists()

_last_flush = [0.0]
def _flush_status(force=False):
    _now = _time.monotonic()
    if not force and (_now - _last_flush[0]) < 0.25:
        return
    _last_flush[0] = _now
    _tmp = _status_file.with_name(_status_file.name + '.' + str(_os.getpid()) + '.tmp')
    try:
        _tmp.write_text(_json.dumps(dict(entry['progress']), ensure_ascii=False), encoding='utf-8')
        _tmp.replace(_status_file)
    except Exception:
        pass

class _ProgressDict(dict):
    def update(self, *args, **kwargs):
        _old_stage = self.get('stage')
        _old_err = self.get('error')
        _old_res = self.get('result')
        super().update(*args, **kwargs)
        _force = (
            self.get('stage') != _old_stage
            or self.get('error') != _old_err
            or self.get('result') != _old_res
        )
        _flush_status(force=_force)

_cancel_obj = _CancelFlag()
entry = {
    'id': _d['job_id'],
    'cancel': _cancel_obj,
    'lock': _threading.Lock(),
    'lease': _time.monotonic(),
    'progress': _ProgressDict(_d.pop('initial_progress')),
}
_flush_status(force=True)

_stop_watch = _threading.Event()
def _watch_control():
    while not _stop_watch.is_set():
        try:
            if _cancel_file.exists():
                _cancel_obj.set()
            if _lease_file.exists():
                _raw_ts = _lease_file.read_text(encoding='utf-8').strip()
                _lease_wall = float(_raw_ts) if _raw_ts else _lease_file.stat().st_mtime
            else:
                _lease_wall = _start_wall
            _age = max(0.0, _time.time() - _lease_wall)
            if _age <= 420:
                entry['lease'] = _time.monotonic() - _age
        except Exception:
            pass
        _stop_watch.wait(0.5)

_wt = _threading.Thread(target=_watch_control, daemon=True)
_wt.start()
try:
    _ns = {}
    exec(_worker_source, _ns)
    _ns['run'](_d, entry)
except Exception as _exc:
    with entry['lock']:
        entry['progress'].update(stage='error', error='GPU模型同步子进程失败（' + type(_exc).__name__ + '），保留已有.part供重试')
finally:
    _d.pop('token', None)
    _stop_watch.set()
    with entry['lock']:
        _flush_status(force=True)
'''

SYNC_CONTROL = '''
import base64, json, os, subprocess, sys, tempfile, time
from pathlib import Path
d = json.loads(base64.b64decode(_payload))
if time.time() > d['expires_at']:
    raise RuntimeError('模型同步控制请求已过期，未重放操作')

_state_dir = Path(tempfile.gettempdir()) / 'drawing_sync_jobs'
_state_dir.mkdir(parents=True, exist_ok=True)
if os.name != 'nt':
    try:
        _state_dir.chmod(0o700)
    except OSError:
        pass

def _touch_lease(entry):
    try:
        entry['lease_file'].write_text(str(time.time()), encoding='utf-8')
    except OSError:
        pass

def _read_snapshot(entry):
    rc = entry['proc'].poll()
    sf = entry['status_file']
    if sf.exists():
        try:
            data = json.loads(sf.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                entry['last_progress'] = data
        except Exception:
            pass
    snap = dict(entry['last_progress'])
    if rc is not None and snap.get('stage') in ('preparing', 'downloading', 'verifying'):
        snap['stage'] = 'error'
        snap['error'] = f'模型同步子进程异常退出（code={rc}），保留已有.part供重试'
        entry['last_progress'] = dict(snap)
    if rc is not None and snap.get('stage') in ('ready', 'error', 'cancelled'):
        for f in (entry['lease_file'], entry['cancel_file']):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
    return snap

entry = _jobs.get(d['path'])
if d.get('action') == 'start':
    fingerprint = {k:d.get(k) for k in ('file_id','size','modified_at','md5')}
    if entry and entry['proc'].poll() is None:
        # Idempotently attach to an already-running subprocess on retry.
        if entry['fingerprint'] != fingerprint:
            raise RuntimeError('该模型路径有未结束的下载，请等待结束后重试')
    else:
        jid = d['job_id']
        init_prog = {'stage':'preparing','filename':d['relative'].rsplit('/',1)[-1],
                     'downloaded_bytes':0,'total_bytes':int(d.get('size') or 0),'error':None}
        status_file = _state_dir / f'status_{jid}.json'
        lease_file = _state_dir / f'lease_{jid}.txt'
        cancel_file = _state_dir / f'cancel_{jid}.flag'
        for stale in (status_file, cancel_file):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
        lease_file.write_text(str(time.time()), encoding='utf-8')
        status_file.write_text(json.dumps(init_prog, ensure_ascii=False), encoding='utf-8')
        child_payload = dict(d)
        child_payload['status_file'] = str(status_file)
        child_payload['lease_file'] = str(lease_file)
        child_payload['cancel_file'] = str(cancel_file)
        child_payload['worker_source'] = WORKER_SOURCE
        child_payload['initial_progress'] = init_prog
        popen_kw = {'stdin': subprocess.PIPE, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL}
        if os.name != 'nt':
            popen_kw['start_new_session'] = True
        proc = subprocess.Popen([sys.executable, '-u', '-c', RUNNER_SOURCE], **popen_kw)
        proc.stdin.write(json.dumps(child_payload).encode('utf-8'))
        proc.stdin.close()
        child_payload.pop('token', None)
        entry = {'id': jid, 'fingerprint': fingerprint, 'proc': proc, 'pid': proc.pid,
                 'status_file': status_file, 'lease_file': lease_file, 'cancel_file': cancel_file,
                 'last_progress': init_prog}
        _jobs[d['path']] = entry
elif not entry or entry['id'] != d['job_id']:
    raise RuntimeError('GPU模型下载job丢失，未确认同步完成')

if d.get('action') == 'cancel':
    try:
        entry['cancel_file'].write_text('1', encoding='utf-8')
    except OSError:
        pass
else:
    _touch_lease(entry)

snapshot = _read_snapshot(entry)
snapshot['job_id'] = entry['id']
snapshot['pid'] = entry.get('pid')
total = snapshot['total_bytes']
snapshot['download_progress'] = min(1.0, snapshot['downloaded_bytes']/total) if total else None
print('DRAWING_RESULT:'+json.dumps(snapshot))
'''

SYNC_CODE = 'exec(' + repr(SYNC_CONTROL.replace('WORKER_SOURCE', repr(SYNC_WORKER)).replace('RUNNER_SOURCE', repr(SYNC_SUBPROCESS_BOOTSTRAP))) + ", {'_jobs':globals().setdefault('_drawing_model_jobs',{}), '_payload':PAYLOAD})"


class Comfy:
    def __init__(self, runtime, *, data_dir=None):
        self.runtime = runtime
        self.sync_locks = {}
        self.execution_streams = {}
        self.execution_ports = {}
        self.sync_poll_interval = 2.0
        self.sync_poll_max_timeouts = 6
        self.sync_start_max_timeouts = 3
        self.asset_cache = _StaticAssetCache()
        self.bundle_cache = FrontendBundleCache(Path(data_dir) / 'comfy_static_cache') if data_dir is not None else None
        self._bundle_sync_task = None
        self._bundle_synced_endpoint = None
        self.mux = ComfyMuxBridge(runtime, on_endpoint_change=self._on_endpoint_change)

    def _on_endpoint_change(self):
        self.asset_cache.clear()
        self._bundle_synced_endpoint = None

    def schedule_prewarm(self):
        self.mux.schedule_prewarm()
        self.schedule_frontend_sync()

    def schedule_frontend_sync(self):
        if self.bundle_cache is None:
            return
        endpoint = (self.runtime.handle or {}).get('endpoint')
        if endpoint and endpoint == self._bundle_synced_endpoint and self.bundle_cache.active_version:
            return
        if self._bundle_sync_task is not None and not self._bundle_sync_task.done():
            return
        async def _sync():
            try:
                await self.sync_frontend_bundle()
            except Exception as exc:
                log.debug('Comfy frontend bundle sync skipped: %s', exc)
        self._bundle_sync_task = asyncio.create_task(_sync())

    async def sync_frontend_bundle(self):
        if self.bundle_cache is None:
            return {'status': 'disabled'}
        await self.mux.ensure_ready()
        known_version = self.bundle_cache.active_version
        bundle = await self.mux.fetch_frontend_bundle(known_version=known_version, timeout=90)
        version_tag = bundle.get('version') or ''
        if bundle.get('status') == 'ok' and version_tag and bundle.get('archive'):
            file_count = await asyncio.to_thread(self.bundle_cache.install_archive, version_tag, bundle['archive'])
            log.info('Synced ComfyUI frontend static bundle %s (%d files)', version_tag, file_count)
        self._bundle_synced_endpoint = (self.runtime.handle or {}).get('endpoint')
        return {'status': bundle.get('status'), 'version': version_tag}

    def clear_asset_cache(self):
        self.asset_cache.clear()

    async def close(self, *, delete_remote: bool = False):
        if self._bundle_sync_task is not None and not self._bundle_sync_task.done():
            self._bundle_sync_task.cancel()
        self._bundle_sync_task = None
        for cid in list(self.execution_streams):
            await self.close_execution(cid)
        self.asset_cache.clear()
        await self.mux.close(delete_remote=delete_remote)

    async def _run(self, source, payload, timeout=120, *, interrupt_on_timeout=True):
        encoded = base64.b64encode(jsonlib.dumps(payload).encode()).decode()
        options = {} if interrupt_on_timeout else {'interrupt_on_timeout': False}
        result = await self.runtime.execute(source.replace('PAYLOAD', repr(encoded)), timeout=timeout, **options)
        if result.get('executionError'):
            # Do not reflect code/input/token-containing remote tracebacks to HTTP clients.
            raise AdapterError('GPU侧操作失败：' + str(result['executionError'].get('name') or 'ExecutionError'))
        lines = [v[len(PREFIX):] for v in result.get('stdout', '').splitlines() if v.startswith(PREFIX)]
        if not lines:
            raise AdapterError('GPU侧操作缺少完成结果')
        return jsonlib.loads(lines[-1])

    @staticmethod
    def _port(port=8188):
        p = int(port or 8188)
        if p not in ALLOWED_PORTS:
            raise AdapterError('ComfyUI端口无效')
        return p

    @staticmethod
    def _path(path):
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or '\\' in path or '..' in PurePosixPath(parsed.path).parts:
            raise AdapterError('ComfyUI代理路径无效')
        return path.lstrip('/')

    def _touch_runtime(self):
        touch = getattr(self.runtime, 'touch_activity', None)
        if callable(touch):
            touch(persist=False)

    async def raw_request(self, method, path, json=None, data=None, params=None, headers=None, timeout=120, files=None, port=8188):
        self._touch_runtime()
        headers = dict(headers or {})
        if files:
            # Encode multipart locally without making an outbound request; binary preserved.
            request = httpx.Request(method, 'http://127.0.0.1/', data=data, files=files)
            data = request.read()
            headers['Content-Type'] = request.headers['content-type']
        elif json is not None:
            data = jsonlib.dumps(json).encode('utf-8')
            headers.setdefault('Content-Type', 'application/json')
        elif isinstance(data, dict):
            data = urlencode(data).encode('utf-8')
            headers.setdefault('Content-Type', 'application/x-www-form-urlencoded')
        if isinstance(data, str):
            data = data.encode('utf-8')
        return await self.mux.http_request(
            method.upper(), self._path(path), port=self._port(port),
            params=params, data=data, headers=headers, timeout=timeout,
        )

    async def request(self, method, path, json=None, data=None, **kwargs):
        r = await self.raw_request(method, path, json=json, data=data, **kwargs)
        if r['status'] >= 400:
            # Comfy validation details contain useful node diagnostics, no transport secrets.
            detail = r['body'].decode(errors='replace')[:3000] if 'json' in r['headers'].get('Content-Type', r['headers'].get('content-type', '')) else ''
            raise AdapterError(f"ComfyUI HTTP {r['status']}" + (': ' + detail if detail else ''))
        content_type = next((v for k, v in r['headers'].items() if k.lower() == 'content-type'), '')
        return jsonlib.loads(r['body']) if 'json' in content_type and r['body'] else r['body']

    async def proxy(self, path, request):
        from starlette.responses import Response
        method = request.method.upper()
        query = list(request.query_params.multi_items())
        safe_headers = {k: v for k, v in request.headers.items() if k.lower() in {'content-type', 'accept', 'if-none-match', 'if-modified-since', 'range'}}
        norm_path = self._path(path)
        endpoint = (self.runtime.handle or {}).get('endpoint')
        cache_eligible = method == 'GET' and 'range' not in {k.lower() for k in safe_headers}
        cache_key = norm_path + ('?' + urlencode(query) if query else '')
        if cache_eligible:
            inm = next((v for k, v in safe_headers.items() if k.lower() == 'if-none-match'), None)
            if not query and self.bundle_cache is not None:
                disk_hit = self.bundle_cache.lookup(norm_path)
                if disk_hit is not None:
                    etag = disk_hit['headers'].get('ETag')
                    if inm and etag and inm == etag:
                        return Response(b'', status_code=304, headers=dict(disk_hit['headers']))
                    return Response(disk_hit['body'], status_code=200, headers=dict(disk_hit['headers']))
            cached = self.asset_cache.get(endpoint, 8188, cache_key)
            if cached is not None:
                etag = next((v for k, v in cached['headers'].items() if k.lower() == 'etag'), None)
                if inm and etag and inm == etag:
                    return Response(b'', status_code=304, headers=dict(cached['headers']))
                return Response(cached['body'], status_code=200, headers=dict(cached['headers']))
        r = await self.raw_request(method, norm_path, data=await request.body(), params=query, headers=safe_headers)
        headers = dict(r['headers'])
        for key in list(headers):
            if key.lower() == 'location' and headers[key].startswith('/'):
                headers[key] = '/comfy' + headers[key]
        content_type = next((v for k, v in headers.items() if k.lower() == 'content-type'), '')
        body = r['body']
        if cache_eligible and r['status'] == 200 and 'text/html' not in content_type:
            cacheable, immutable = _StaticAssetCache.classify(norm_path, headers)
            if cacheable:
                self.asset_cache.put(endpoint, 8188, cache_key, headers, body, immutable=immutable)
                cached_entry = self.asset_cache.get(endpoint, 8188, cache_key)
                if cached_entry is not None:
                    headers = dict(cached_entry['headers'])
        if 'text/html' in content_type:
            # Base href keeps official frontend assets/API under the authenticated mount.
            body = body.replace(b'<head>', b'<head><base href="/comfy/">', 1)
            body = body.replace(b'="/assets/', b'="/comfy/assets/').replace(b"='/assets/", b"='/comfy/assets/")
            # Official frontend commonly constructs absolute /ws and /api URLs. Rewrite
            # same-origin paths centrally while leaving external extension URLs untouched.
            shim = b'''<script>(()=>{const fix=u=>{try{const x=new URL(u,location.href);if(x.origin===location.origin&&!x.pathname.startsWith('/comfy/')){x.pathname='/comfy'+x.pathname;return x.href}}catch{}return u};const F=window.fetch;window.fetch=(u,o)=>F(u instanceof Request?new Request(fix(u.url),u):fix(u),o);const W=window.WebSocket;window.WebSocket=class extends W{constructor(u,p){const x=new URL(u,location.href);if(x.host===location.host&&!x.pathname.startsWith('/comfy/'))x.pathname='/comfy'+x.pathname;super(x.href,p)}};const O=XMLHttpRequest.prototype.open;XMLHttpRequest.prototype.open=function(m,u,...a){return O.call(this,m,fix(u),...a)}})();</script>'''
            body = body.replace(b'<head>', b'<head>' + shim, 1)
        return Response(body, status_code=r['status'], headers=headers)

    async def _execution_control(self, source, payload, timeout=25):
        # Isolate reader globals from later cells and native UI connections.
        wrapped = 'exec(' + repr(source.replace('PAYLOAD', '_payload')) + ", {'_drawing_ws':globals().setdefault('_drawing_task_ws',{}), '_payload':PAYLOAD})"
        try:
            async with asyncio.timeout(timeout):
                return await self._run(wrapped, payload, timeout=timeout, interrupt_on_timeout=False)
        except TimeoutError:
            raise AdapterError('GPU控制通道轮询超时，将自动重试') from None

    async def object_info_for(self, classes, port=8188):
        """Fetch /object_info schemas only for the specified node classes concurrently."""
        unique = list(dict.fromkeys(str(c) for c in (classes or []) if c))
        if not unique:
            return {}
        port = self._port(port)
        responses = await asyncio.gather(
            *(self.raw_request('GET', '/object_info/' + quote(cls, safe=''), port=port, timeout=15) for cls in unique)
        )
        out = {}
        for cls, resp in zip(unique, responses):
            if resp['status'] == 200 and resp['body']:
                parsed = jsonlib.loads(resp['body'])
                if isinstance(parsed, dict):
                    if cls in parsed or 'input' not in parsed:
                        out.update(parsed)
                    else:
                        out[cls] = parsed
            elif resp['status'] != 404:
                return await self.request('GET', '/object_info', port=port)
        return out

    async def active_ports(self, ports=(8188, 8189)):
        return await self.mux.active_ports([self._port(p) for p in ports], timeout=15)

    async def open_execution(self, client_id, port=8188):
        port = self._port(port)
        self.execution_ports[client_id] = port
        await self.close_execution(client_id, keep_port=True)
        stream = await self.mux.open_ws(urlencode({'clientId': client_id}), port=port, filter_exec=True, timeout=15)
        events = collections.deque(maxlen=512)
        entry = {'stream': stream, 'events': events, 'closed': False, 'task': None}
        async def _pump():
            try:
                while True:
                    msg = await stream.receive()
                    if msg is None:
                        break
                    if msg[0] == 'text':
                        try:
                            ev = jsonlib.loads(msg[1])
                        except ValueError:
                            continue
                        if isinstance(ev, dict):
                            events.append(ev)
            finally:
                entry['closed'] = True
        entry['task'] = asyncio.create_task(_pump())
        self.execution_streams[client_id] = entry
        return {'ok': True}

    def _drain_execution_events(self, client_id):
        entry = self.execution_streams.get(client_id)
        if not entry:
            return [], True
        drained = list(entry['events'])
        entry['events'].clear()
        return drained, bool(entry['closed'] or entry['stream'].closed)

    async def poll_execution(self, client_id):
        if client_id not in self.execution_streams:
            await self.open_execution(client_id, port=self.execution_ports.get(client_id, 8188))
        events, closed = self._drain_execution_events(client_id)
        if closed:
            await self.open_execution(client_id, port=self.execution_ports.get(client_id, 8188))
        return events

    async def poll_task_state(self, client_id, prompt_id, port=8188):
        """Drain push-buffered WS progress events plus fetch /history and /queue over the mux."""
        port = self._port(port)
        if client_id not in self.execution_streams:
            try:
                await self.open_execution(client_id, port=port)
            except Exception:
                pass
        events, closed = self._drain_execution_events(client_id)
        pid = str(prompt_id)
        hr = await self.raw_request('GET', f'/history/{quote(pid, safe="")}', port=port, timeout=15)
        if hr['status'] >= 400:
            raise AdapterError(f"ComfyUI HTTP {hr['status']}")
        history = jsonlib.loads(hr['body']) if hr['body'] else {}
        item = history.get(pid) if isinstance(history, dict) else None
        state = item.get('status', {}) if isinstance(item, dict) else {}
        queue_data = {}
        if not (state.get('completed') or state.get('status_str') == 'error'):
            qr = await self.raw_request('GET', '/queue', port=port, timeout=15)
            if qr['status'] >= 400:
                raise AdapterError(f"ComfyUI HTTP {qr['status']}")
            queue_data = jsonlib.loads(qr['body']) if qr['body'] else {}
            active = (queue_data.get('queue_running', []) if isinstance(queue_data, dict) else []) + (queue_data.get('queue_pending', []) if isinstance(queue_data, dict) else [])
            if not item and not any(str(q[1]) == pid for q in active):
                hr2 = await self.raw_request('GET', f'/history/{quote(pid, safe="")}', port=port, timeout=15)
                if hr2['status'] == 200 and hr2['body']:
                    history = jsonlib.loads(hr2['body'])
        if closed:
            try:
                await self.open_execution(client_id, port=self.execution_ports.get(client_id, port))
            except Exception:
                pass
        return {'events': events, 'history': history or {}, 'queue': queue_data or {}}

    async def close_execution(self, client_id, *, keep_port: bool = False):
        if not keep_port:
            self.execution_ports.pop(client_id, None)
        entry = self.execution_streams.pop(client_id, None)
        if entry is None:
            return
        task = entry.get('task')
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await entry['stream'].close()

    async def websocket_proxy(self, ws):
        # The caller MUST authenticate before invoking. Browser credentials never enter GPU.
        await ws.accept()
        client = ws.query_params.get('clientId') or uuid.uuid4().hex
        try:
            stream = await self.mux.open_ws(urlencode({'clientId': client}), port=8188, filter_exec=False, timeout=20)
        except Exception:
            try:
                await ws.close(code=1011)
            except RuntimeError:
                pass
            return
        async def _browser_to_comfy():
            while True:
                msg = await ws.receive()
                if msg['type'] == 'websocket.disconnect':
                    break
                if msg.get('text') is not None:
                    await stream.send_text(msg['text'])
                elif msg.get('bytes') is not None:
                    await stream.send_bytes(msg['bytes'])
        async def _comfy_to_browser():
            while True:
                item = await stream.receive()
                if item is None:
                    break
                if item[0] == 'text':
                    await ws.send_text(item[1])
                else:
                    await ws.send_bytes(item[1])
        tasks = [asyncio.create_task(_browser_to_comfy()), asyncio.create_task(_comfy_to_browser())]
        try:
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await stream.close()
            try:
                await ws.close()
            except Exception:
                pass

    def model_path(self, row):
        kind = row.get('kind') or row.get('type') or row.get('category')
        aliases = {'checkpoint': 'checkpoints', 'lora': 'loras', 'upscale': 'upscale_models', 'upscaler': 'upscale_models', 'SEEDVR2': 'seedvr2'}
        kind = aliases.get(kind, kind)
        if kind not in KINDS:
            # Owner can assign a meaningful category to previously unclassified custom models.
            raise AdapterError('请先将模型分类设置为ComfyUI实际模型目录')
        name = row.get('filename') or row.get('name')
        if not name or '/' in name or '\\' in name or name in ('.', '..'):
            raise AdapterError('模型文件名无效')
        return ('SEEDVR2' if kind == 'seedvr2' else kind) + '/' + name

    async def sync_model(self, row, drive, on_progress=None):
        if row.get('unindexed'):
            name = row.get('filename') or row.get('comfy_name') or row.get('name') or row.get('id') or '未知模型'
            raise AdapterError(f'模型 {name} 尚未在 Google Drive 中找到，请先上传至对应目录并点击「扫描新模型」')
        relative = self.model_path(row)
        raw_fid = row.get('drive_file_id') or row.get('file_id')
        if not raw_fid:
            fallback_id = row.get('id')
            if fallback_id and not any(ch in str(fallback_id) for ch in ('.', '/', '\\')):
                raw_fid = fallback_id
            else:
                name = row.get('filename') or row.get('name') or fallback_id or '未知模型'
                raise AdapterError(f'模型 {name} 未关联 Google Drive 文件，请先上传至对应目录并点击「扫描新模型」')
        ident = file_id(raw_fid)
        lock = self.sync_locks.setdefault(relative, asyncio.Lock())
        async with lock:
            meta = await drive.metadata(ident)
            control = {'path': COMFY + '/models/' + relative, 'job_id': uuid.uuid4().hex}
            endpoint = self.runtime.handle.get('endpoint')
            async def command(payload, timeout=30):
                # Include queueing behind other kernel work in the deadline.
                try:
                    async with asyncio.timeout(timeout):
                        return await self._run(SYNC_CODE, {**payload, 'expires_at': time.time()+timeout},
                                               timeout=timeout, interrupt_on_timeout=False)
                except TimeoutError:
                    raise SyncPollTimeoutError('模型同步控制通道超时，未中断内核；远端结果未确认') from None
            try:
                start_timeouts = 0
                while True:
                    if self.runtime.handle.get('endpoint') != endpoint:
                        raise AdapterError('GPU实例已改变，模型同步结果未确认')
                    try:
                        snapshot = await command({
                            **control,
                            'action': 'start',
                            'file_id': ident,
                            'relative': relative,
                            'size': int(meta.get('size') or 0),
                            'modified_at': meta.get('modifiedTime'),
                            'md5': meta.get('md5Checksum'),
                            'token': await drive.access_token(),
                        })
                        break
                    except SyncPollTimeoutError as exc:
                        start_timeouts += 1
                        if self.runtime.handle.get('endpoint') != endpoint:
                            raise AdapterError('GPU实例已改变，模型同步结果未确认') from None
                        log.warning(
                            'Model sync start timeout %d/%d for %s: %s',
                            start_timeouts, self.sync_start_max_timeouts, relative, exc,
                        )
                        if start_timeouts >= self.sync_start_max_timeouts:
                            raise
                        await asyncio.sleep(min(5.0, max(0.0, float(self.sync_poll_interval)) * start_timeouts))
                control['job_id'] = snapshot['job_id']
                consecutive_poll_timeouts = 0
                while True:
                    if on_progress:
                        value = on_progress({k: v for k, v in snapshot.items() if k not in {'result', 'job_id'}})
                        if inspect.isawaitable(value):
                            await value
                    if snapshot['stage'] == 'ready':
                        result = snapshot['result']
                        await self._link_vfi_weight(row)
                        return result
                    if snapshot['stage'] in {'error', 'cancelled'}:
                        raise AdapterError(snapshot.get('error') or '模型同步未完成，保留.part供重试')
                    await asyncio.sleep(self.sync_poll_interval)
                    while True:
                        if self.runtime.handle.get('endpoint') != endpoint:
                            raise AdapterError('GPU实例已改变，模型同步结果未确认')
                        try:
                            snapshot = await command({**control, 'action': 'poll'})
                            consecutive_poll_timeouts = 0
                            break
                        except SyncPollTimeoutError as exc:
                            consecutive_poll_timeouts += 1
                            if self.runtime.handle.get('endpoint') != endpoint:
                                raise AdapterError('GPU实例已改变，模型同步结果未确认') from None
                            log.warning(
                                'Model sync poll timeout %d/%d for %s: %s',
                                consecutive_poll_timeouts, self.sync_poll_max_timeouts, relative, exc,
                            )
                            if consecutive_poll_timeouts >= self.sync_poll_max_timeouts:
                                raise
                            await asyncio.sleep(min(5.0, max(0.0, float(self.sync_poll_interval)) * consecutive_poll_timeouts))
            except AdapterError as exc:
                # Do not replay an ambiguous start/poll or report ready on disconnect.
                raise AdapterError('模型同步未确认完成，保留已有.part；远端job可能仍在结束，请重试时协调：' + str(exc)) from None
            except BaseException:
                # Cooperative cancellation affects this download only, never the kernel.
                try:
                    if self.runtime.handle.get('endpoint') == endpoint:
                        await command({**control, 'action': 'cancel'}, timeout=15)
                except (Exception, asyncio.CancelledError):
                    pass  # A disconnected worker stops when its lease expires.
                raise

    async def _link_vfi_weight(self, row):
        """RIFE loads ckpts from the custom node folder; point it at the Drive-synced file."""
        kind = row.get('kind') or row.get('type') or row.get('category')
        if kind != 'vfi_models':
            return
        name = row.get('filename') or row.get('name')
        if not name or '/' in str(name) or '\\' in str(name) or name in ('.', '..'):
            return
        src = COMFY + '/models/vfi_models/' + name
        dest = COMFY + '/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/' + name
        script = (
            'from pathlib import Path\n'
            'src, dest = Path(' + repr(src) + '), Path(' + repr(dest) + ')\n'
            'dest.parent.mkdir(parents=True, exist_ok=True)\n'
            'if src.exists() and dest.resolve() != src.resolve():\n'
            '    dest.unlink(missing_ok=True)\n'
            '    dest.symlink_to(src)\n'
        )
        result = await self.runtime.execute(script, timeout=30)
        if result.get('executionError'):
            raise AdapterError('补帧模型未能链接到 RIFE 目录')

    async def remove_model(self, row):
        relative = self.model_path(row)
        path = COMFY + '/models/' + relative
        result = await self.runtime.execute('from pathlib import Path\np=Path(' + repr(path) + ')\np.unlink(missing_ok=True)\np.with_name(p.name+\'.drive.json\').unlink(missing_ok=True)', timeout=30)
        if result.get('executionError'):
            raise AdapterError('GPU模型缓存删除失败')
        return {'path': relative, 'removed': True}
