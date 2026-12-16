"""Zero-local-disk (Server streaming) and Colab-turbo model downloader into Google Drive."""
from __future__ import annotations

import asyncio
import base64
import ctypes
import hashlib
import gc
import inspect
import ipaddress
import json
import logging
import mimetypes
import os
import re
import socket
import sys
import time
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlencode, urlsplit

import httpx

from .drive import KINDS, MODEL_EXT, file_id as validate_drive_file_id
from .model_catalog import (
    get_pack,
    hf_resolve_url,
    lookup_catalog_model,
    normalize_hf_endpoint,
    parse_model_source_url,
    resolve_workflow_downloads,
)
from .runtime import AdapterError, private_json

log = logging.getLogger(__name__)

CHUNK_ALIGNMENT = 256 * 1024
DEFAULT_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB (32 × 256 KiB)
STREAM_READ_PIECE_BYTES = 256 * 1024  # 256 KiB fixed read/write slice
PROGRESS_PERSIST_INTERVAL_SEC = 10.0
HF_HOSTS = frozenset({'huggingface.co', 'www.huggingface.co', 'hf-mirror.com'})
CIVITAI_HOSTS = frozenset({'civitai.com', 'www.civitai.com'})
_DRIVE_UPLOAD_HOSTS = frozenset({'www.googleapis.com', 'content.googleapis.com'})
_FAKE_IP_NET = ipaddress.ip_network('198.18.0.0/15')
_LOCAL_HOST_SUFFIXES = ('.local', '.localhost', '.internal')
KIND_ALIASES = {
    'checkpoint': 'checkpoints',
    'lora': 'loras',
    'unet': 'diffusion_models',
    'upscale': 'upscale_models',
}
MAX_STORED_JOBS = 200
MAX_REDIRECTS = 10
USER_AGENT = 'Mozilla/5.0 (DrawingStudio/1.1.2)'


def _resolve_default_chunk_bytes() -> int:
    raw = os.environ.get('DRAWING_DOWNLOAD_CHUNK_MB', '').strip()
    if not raw:
        return DEFAULT_UPLOAD_CHUNK_BYTES
    try:
        mb = max(1.0, min(32.0, float(raw)))
    except ValueError:
        return DEFAULT_UPLOAD_CHUNK_BYTES
    aligned = int(round((mb * 1024 * 1024) / CHUNK_ALIGNMENT)) * CHUNK_ALIGNMENT
    return max(CHUNK_ALIGNMENT, aligned)


def _trim_process_memory():
    """Encourage CPython and glibc to return released download arenas to the OS."""
    gc.collect()
    if sys.platform.startswith('linux'):
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass


async def _iter_memoryview_slices(mv: memoryview, length: int, slice_size: int = STREAM_READ_PIECE_BYTES):
    """Yield slices from a preallocated memoryview without copying the whole chunk."""
    pos = 0
    while pos < length:
        end = min(pos + slice_size, length)
        yield bytes(mv[pos:end])
        pos = end

COLAB_WORKER_SCRIPT = r'''
import ctypes, gc, hashlib, ipaddress, json, mimetypes, os, queue, re, shutil, signal, socket, sys, threading, time
from pathlib import Path
from urllib.parse import urlsplit
import requests

cfg = json.loads(sys.stdin.read())
status_path = Path(cfg['status_path'])
url = cfg['url']
filename = cfg['filename']
kind = cfg['kind']
folder_id = cfg['folder_id']
drive_token = cfg['drive_token']
hf_token = cfg.get('hf_token') or ''
civitai_token = cfg.get('civitai_token') or ''
expected_sha256 = (cfg.get('expected_sha256') or '').lower()
also_cache_gpu = bool(cfg.get('also_cache_gpu'))
gpu_path_str = cfg.get('gpu_path') or ''
skip_existing = bool(cfg.get('skip_existing', True))
chunk_size = max(64 * 1024 * 1024, int(cfg.get('chunk_size') or 64 * 1024 * 1024))
slice_size = 1024 * 1024

stop_flag = False
def _on_term(_sig, _frm):
    global stop_flag
    stop_flag = True
signal.signal(signal.SIGTERM, _on_term)

def write_status(**patch):
    cur = {}
    if status_path.exists():
        try:
            cur = json.loads(status_path.read_text(encoding='utf-8'))
        except Exception:
            cur = {}
    cur.update(patch)
    cur['updated_at'] = time.time()
    tmp = status_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(cur, ensure_ascii=False), encoding='utf-8')
    os.chmod(tmp, 0o600)
    tmp.replace(status_path)

def _is_bad_ip(ip_str):
    try:
        addr = ipaddress.ip_address(ip_str.split('%', 1)[0])
    except ValueError:
        return True
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved or addr.is_unspecified)

def _validate_colab_url(target_url):
    sp = urlsplit(str(target_url or '').strip())
    if sp.scheme.lower() != 'https':
        raise RuntimeError('Colab 下载地址必须为 HTTPS 协议')
    host = (sp.hostname or '').lower()
    if not host or host == 'localhost' or host.endswith(('.local', '.localhost', '.internal')):
        raise RuntimeError('拒绝访问本地或保留域名')
    try:
        ipaddress.ip_address(host)
        if _is_bad_ip(host):
            raise RuntimeError('拒绝访问内网或回环地址')
        return
    except ValueError:
        pass
    if any(os.environ.get(k) for k in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')):
        return
    port = sp.port or 443
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RuntimeError(f'域名解析失败（{host}）：{exc}') from None
    for info in infos:
        if _is_bad_ip(info[4][0]):
            raise RuntimeError('拒绝访问内网、云元数据或保留地址')

def upstream_headers_for(target_url, offset=0):
    host = (urlsplit(target_url).hostname or '').lower()
    hdrs = {'User-Agent': 'Mozilla/5.0 (DrawingStudio-Colab/1.1.2)'}
    if hf_token and host in {'huggingface.co', 'www.huggingface.co', 'hf-mirror.com'}:
        hdrs['Authorization'] = 'Bearer ' + hf_token
    if civitai_token and host in {'civitai.com', 'www.civitai.com'}:
        hdrs['Authorization'] = 'Bearer ' + civitai_token
    if offset > 0:
        hdrs['Range'] = f'bytes={offset}-'
    return hdrs

def main():
    write_status(pid=os.getpid(), status='probing', downloaded_bytes=0, total_bytes=0, speed_bps=0)
    drive_sess = requests.Session()
    up_sess = requests.Session()
    def drive_req(method, req_url, **kwargs):
        hdrs = {'Authorization': 'Bearer ' + drive_token, **(kwargs.pop('headers', None) or {})}
        return drive_sess.request(method, req_url, headers=hdrs, timeout=(30, 180), **kwargs)

    cur_url = url
    total_bytes = 0
    for _ in range(10):
        _validate_colab_url(cur_url)
        hr = up_sess.head(cur_url, headers=upstream_headers_for(cur_url), allow_redirects=False, timeout=(20, 45))
        if hr.status_code in (301, 302, 303, 307, 308) and hr.headers.get('location'):
            nxt = hr.headers['location']
            if nxt.startswith('/'):
                sp = urlsplit(cur_url)
                nxt = f'{sp.scheme}://{sp.netloc}{nxt}'
            cur_url = nxt
            continue
        if hr.status_code == 200:
            total_bytes = int(hr.headers.get('content-length') or 0)
        break

    if skip_existing:
        q = f"trashed=false and '{folder_id}' in parents and name='{filename}'"
        lr = drive_req('GET', 'https://www.googleapis.com/drive/v3/files', params={
            'q': q, 'pageSize': 10, 'fields': 'files(id,name,size,modifiedTime,md5Checksum,sha256Checksum)',
            'supportsAllDrives': 'true', 'includeItemsFromAllDrives': 'true',
        })
        if lr.status_code == 200:
            for existing in (lr.json().get('files') or []):
                esize = int(existing.get('size') or 0)
                if (total_bytes > 0 and esize == total_bytes) or (total_bytes == 0 and esize > 0):
                    write_status(status='completed', skipped=True, downloaded_bytes=esize, total_bytes=esize, drive_row=existing)
                    drive_sess.close()
                    up_sess.close()
                    return

    mime = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
    ses_hdrs = {'X-Upload-Content-Type': mime}
    if total_bytes > 0:
        ses_hdrs['X-Upload-Content-Length'] = str(total_bytes)
    sr = drive_req(
        'POST',
        'https://www.googleapis.com/upload/drive/v3/files',
        params={'uploadType': 'resumable', 'fields': 'id,name,size,mimeType,modifiedTime,md5Checksum,sha256Checksum,parents,webViewLink', 'supportsAllDrives': 'true'},
        json={'name': filename, 'parents': [folder_id]},
        headers=ses_hdrs,
    )
    sr.raise_for_status()
    upload_url = sr.headers['location']

    gpu_part = None
    gpu_dest = Path(gpu_path_str) if (also_cache_gpu and gpu_path_str and kind != 'llm') else None
    gpu_fp = None
    if gpu_dest:
        gpu_dest.parent.mkdir(parents=True, exist_ok=True)
        # Skip local GPU cache automatically when Colab scratch disk would dip below 8 GiB free.
        free_disk = shutil.disk_usage(gpu_dest.parent).free
        if total_bytes > 0 and free_disk < total_bytes + 8 * 1024 * 1024 * 1024:
            gpu_dest = None
        else:
            gpu_part = gpu_dest.with_name(gpu_dest.name + '.dl.part')
            gpu_fp = gpu_part.open('wb')

    sha = hashlib.sha256()
    offset = 0
    started_at = time.monotonic()
    last_emit = started_at
    drive_row = None
    stage = bytearray(chunk_size)
    mv = memoryview(stage)
    filled = 0
    produced_bytes = 0
    upload_q = queue.Queue(maxsize=2)
    abort_ev = threading.Event()
    upload_err = []

    def put_bytes(payload_bytes, is_final=False):
        nonlocal offset, drive_row, last_emit
        pos = 0
        total_len = len(payload_bytes)
        while pos < total_len:
            if stop_flag or abort_ev.is_set():
                raise InterruptedError('下载已取消')
            slice_bytes = payload_bytes[pos:] if pos else payload_bytes
            rem_len = len(slice_bytes)
            if total_bytes > 0:
                cr = f'bytes {offset}-{offset + rem_len - 1}/{total_bytes}'
            elif is_final:
                cr = f'bytes {offset}-{offset + rem_len - 1}/{offset + rem_len}'
            else:
                cr = f'bytes {offset}-{offset + rem_len - 1}/*'
            committed = None
            for attempt in range(4):
                try:
                    # Pass contiguous bytes so requests never emits Transfer-Encoding: chunked alongside Content-Length.
                    pr = drive_req(
                        'PUT',
                        upload_url,
                        data=slice_bytes,
                        headers={'Content-Type': mime, 'Content-Range': cr, 'Content-Length': str(rem_len)},
                    )
                    if pr.status_code in (200, 201):
                        drive_row = pr.json()
                        offset += rem_len
                        committed = rem_len
                        break
                    if pr.status_code == 308:
                        rng = re.fullmatch(r'bytes=0-(\d+)', pr.headers.get('range', ''))
                        prev = offset
                        offset = int(rng.group(1)) + 1 if rng else offset + rem_len
                        committed = max(0, offset - prev)
                        break
                    if pr.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(2 ** attempt)
                        continue
                    pr.raise_for_status()
                except requests.RequestException:
                    if attempt >= 3 or stop_flag or abort_ev.is_set():
                        raise
                    time.sleep(2 ** attempt)
                    qr = drive_req('PUT', upload_url, data=b'', headers={'Content-Range': f'bytes */{total_bytes or "*"}', 'Content-Length': '0'})
                    if qr.status_code in (200, 201):
                        drive_row = qr.json()
                        offset = total_bytes or (offset + rem_len)
                        committed = rem_len
                        break
                    if qr.status_code == 308:
                        rng = re.fullmatch(r'bytes=0-(\d+)', qr.headers.get('range', ''))
                        prev = offset
                        confirmed = int(rng.group(1)) + 1 if rng else offset
                        if confirmed > prev:
                            offset = confirmed
                            committed = confirmed - prev
                            break
            if committed is None or committed <= 0:
                raise RuntimeError('Drive 上传分片无进展')
            pos += committed
            now_t = time.monotonic()
            if now_t - last_emit >= 1.5 or is_final:
                elapsed = max(0.1, now_t - started_at)
                speed = int(offset / elapsed)
                write_status(status='downloading', downloaded_bytes=offset, total_bytes=total_bytes, speed_bps=speed)
                last_emit = now_t

    def upload_worker():
        try:
            while True:
                item = upload_q.get()
                if item is None:
                    break
                payload_bytes, is_final = item
                put_bytes(payload_bytes, is_final=is_final)
                del payload_bytes
        except BaseException as exc:
            upload_err.append(exc)
            abort_ev.set()

    uploader_thread = None
    try:
        def open_upstream(resume_offset=0):
            cur = url
            for _ in range(10):
                _validate_colab_url(cur)
                r = up_sess.get(cur, headers=upstream_headers_for(cur, offset=resume_offset), stream=True, allow_redirects=False, timeout=(30, 120))
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get('location'):
                    r.close()
                    nxt = r.headers['location']
                    if nxt.startswith('/'):
                        sp = urlsplit(cur)
                        nxt = f'{sp.scheme}://{sp.netloc}{nxt}'
                    cur = nxt
                    continue
                return r
            raise RuntimeError('上游下载重定向次数过多')

        resp = open_upstream(0)
        resp.raise_for_status()
        if not total_bytes:
            total_bytes = int(resp.headers.get('content-length') or 0)
        write_status(status='downloading', total_bytes=total_bytes, downloaded_bytes=0)

        uploader_thread = threading.Thread(target=upload_worker, daemon=True)
        uploader_thread.start()

        def enqueue_chunk(payload_bytes, is_final):
            while True:
                if upload_err:
                    raise upload_err[0]
                if stop_flag or abort_ev.is_set():
                    raise InterruptedError('下载已取消')
                try:
                    upload_q.put((payload_bytes, is_final), timeout=0.5)
                    return
                except queue.Full:
                    continue

        for stream_attempt in range(8):
            try:
                if resp is None:
                    resp = open_upstream(produced_bytes)
                    if produced_bytes > 0 and resp.status_code != 206:
                        resp.close()
                        raise RuntimeError(f'上游不支持断点续传（HTTP {resp.status_code}）')
                    resp.raise_for_status()
                with resp:
                    for piece in resp.iter_content(chunk_size=slice_size):
                        if upload_err:
                            raise upload_err[0]
                        if stop_flag or abort_ev.is_set():
                            raise InterruptedError('下载已取消')
                        if not piece:
                            continue
                        sha.update(piece)
                        if gpu_fp:
                            gpu_fp.write(piece)
                        p_view = memoryview(piece)
                        p_pos = 0
                        p_len = len(piece)
                        while p_pos < p_len:
                            take = min(chunk_size - filled, p_len - p_pos)
                            mv[filled:filled + take] = p_view[p_pos:p_pos + take]
                            filled += take
                            p_pos += take
                            produced_bytes += take
                            if filled == chunk_size:
                                is_exact_end = bool(total_bytes > 0 and produced_bytes == total_bytes)
                                enqueue_chunk(bytes(mv[:filled]), is_exact_end)
                                filled = 0
                        p_view.release()
                resp = None
                if total_bytes > 0 and produced_bytes < total_bytes:
                    raise requests.exceptions.ChunkedEncodingError(
                        f'Premature EOF: {produced_bytes}/{total_bytes} bytes'
                    )
                break
            except requests.RequestException:
                resp = None
                if stop_flag or abort_ev.is_set() or upload_err or stream_attempt >= 7:
                    raise
                time.sleep(min(15.0, 2.0 * (stream_attempt + 1)))

        if stop_flag:
            raise InterruptedError('下载已取消')

        if filled > 0:
            enqueue_chunk(bytes(mv[:filled]), True)
            filled = 0

        upload_q.put(None)
        uploader_thread.join()
        uploader_thread = None
        if upload_err:
            raise upload_err[0]

        if drive_row is None:
            fr = drive_req('PUT', upload_url, data=b'', headers={'Content-Range': f'bytes */{offset}', 'Content-Length': '0'})
            fr.raise_for_status()
            drive_row = fr.json()

        actual_sha = sha.hexdigest()
        if expected_sha256 and actual_sha.lower() != expected_sha256:
            if drive_row and drive_row.get('id'):
                drive_req('PATCH', f"https://www.googleapis.com/drive/v3/files/{drive_row['id']}", json={'trashed': True}, params={'supportsAllDrives': 'true'})
            raise RuntimeError(f'SHA-256 校验失败: {actual_sha[:16]} != {expected_sha256[:16]}')

        if gpu_fp:
            gpu_fp.close()
            gpu_fp = None
        gpu_ready = False
        if gpu_part and gpu_dest and gpu_part.is_file():
            gpu_part.replace(gpu_dest)
            marker = gpu_dest.with_name(gpu_dest.name + '.drive.json')
            marker.write_text(json.dumps({
                'file_id': (drive_row or {}).get('id'),
                'size': int((drive_row or {}).get('size') or offset),
                'modified_at': (drive_row or {}).get('modifiedTime'),
                'md5': (drive_row or {}).get('md5Checksum'),
            }))
            gpu_ready = True

        write_status(
            status='completed',
            downloaded_bytes=offset,
            total_bytes=total_bytes or offset,
            sha256=actual_sha,
            drive_row=drive_row,
            gpu_cached=gpu_ready,
            gpu_path=str(gpu_dest) if gpu_ready else '',
        )
    except InterruptedError as exc:
        if gpu_fp:
            gpu_fp.close()
        if gpu_part and gpu_part.exists():
            gpu_part.unlink(missing_ok=True)
        write_status(status='cancelled', error=str(exc))
    except Exception as exc:
        if gpu_fp:
            gpu_fp.close()
        if gpu_part and gpu_part.exists():
            gpu_part.unlink(missing_ok=True)
        write_status(status='error', error=str(exc))
    finally:
        abort_ev.set()
        if uploader_thread is not None and uploader_thread.is_alive():
            try:
                upload_q.put_nowait(None)
            except queue.Full:
                pass
            uploader_thread.join(timeout=5)
        mv.release()
        del stage
        drive_sess.close()
        up_sess.close()
        gc.collect()
        if sys.platform.startswith('linux'):
            try:
                ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception:
                pass

if __name__ == '__main__':
    main()
'''


def _normalize_kind(kind: str | None) -> str:
    raw = str(kind or '').strip().lower()
    raw = KIND_ALIASES.get(raw, raw)
    if raw not in KINDS:
        raise AdapterError(f'不支持的模型目录类型：{kind}（支持：{", ".join(KINDS)}）')
    return raw


def _validate_filename(filename: str | None) -> str:
    raw = str(filename or '').strip()
    if not raw or '/' in raw or '\\' in raw or '..' in raw or any(ord(c) < 32 for c in raw):
        raise AdapterError(f'无效的模型文件名：{filename}')
    ext = PurePosixPath(raw).suffix.lower()
    if ext not in MODEL_EXT:
        raise AdapterError(f'不支持的模型扩展名：{ext or "(无)"}（支持：{", ".join(sorted(MODEL_EXT))}）')
    return raw


def _is_forbidden_ip(ip_str: str, *, allow_fake_ip: bool = False) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.split('%', 1)[0])
    except ValueError:
        return True
    if allow_fake_ip and addr in _FAKE_IP_NET:
        return False
    if not allow_fake_ip and addr in _FAKE_IP_NET:
        return True
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _has_outbound_proxy() -> bool:
    return any(
        str(os.environ.get(key) or '').strip()
        for key in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')
    )


def validate_remote_url(url: str, *, allow_private: bool = False, resolve_dns: bool = True) -> str:
    raw = str(url or '').strip()
    parsed = urlsplit(raw)
    allowed_schemes = {'http', 'https'} if allow_private else {'https'}
    if parsed.scheme.lower() not in allowed_schemes:
        raise AdapterError('下载地址必须为 HTTPS 协议' if not allow_private else '下载地址协议无效')
    host = (parsed.hostname or '').strip().lower()
    if not host:
        raise AdapterError('下载地址缺少主机名')
    if allow_private:
        return raw
    if host == 'localhost' or host.endswith(_LOCAL_HOST_SUFFIXES):
        raise AdapterError('拒绝访问本地或保留域名')

    # Reject literal forbidden IPs immediately (including literal 198.18.x.x)
    try:
        ipaddress.ip_address(host)
        if _is_forbidden_ip(host, allow_fake_ip=False):
            raise AdapterError('拒绝访问内网或回环地址')
        return raw
    except ValueError:
        pass

    # In Colab mode (remote download) or outbound proxy mode (HTTP/HTTPS_PROXY),
    # avoid falsely blocking domains due to local Fake-IP/TUN or proxy DNS views.
    if not resolve_dns or _has_outbound_proxy():
        return raw

    port = parsed.port or (443 if parsed.scheme.lower() == 'https' else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise AdapterError(f'域名解析失败（{host}）：{exc}') from None
    if not infos:
        raise AdapterError(f'域名解析为空：{host}')
    for info in infos:
        ip_str = info[4][0]
        if _is_forbidden_ip(ip_str, allow_fake_ip=True):
            raise AdapterError('拒绝访问内网、云元数据或保留地址')
    return raw


def _filename_from_content_disposition(header_val: str | None) -> str:
    raw = str(header_val or '').strip()
    if not raw:
        return ''
    m_star = re.search(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')?([^;\s]+)", raw)
    if m_star:
        return PurePosixPath(unquote(m_star.group(1).strip('"\''))).name
    m_plain = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\s]+)', raw)
    if m_plain:
        val = (m_plain.group(1) or m_plain.group(2) or '').strip('"\'')
        return PurePosixPath(unquote(val)).name
    return ''


def _upstream_headers(url: str, *, hf_token: str = '', civitai_token: str = '', offset: int = 0) -> dict[str, str]:
    host = (urlsplit(url).hostname or '').lower()
    headers = {'User-Agent': USER_AGENT}
    if hf_token and host in HF_HOSTS:
        headers['Authorization'] = 'Bearer ' + hf_token.strip()
    if civitai_token and host in CIVITAI_HOSTS:
        headers['Authorization'] = 'Bearer ' + civitai_token.strip()
    if offset > 0:
        headers['Range'] = f'bytes={offset}-'
    return headers


def _resolve_redirect_url(current_url: str, location: str) -> str:
    if location.startswith(('http://', 'https://')):
        return location
    sp = urlsplit(current_url)
    if location.startswith('//'):
        return f'{sp.scheme}:{location}'
    if location.startswith('/'):
        return f'{sp.scheme}://{sp.netloc}{location}'
    base_dir = sp.path.rsplit('/', 1)[0] if '/' in sp.path else ''
    return f'{sp.scheme}://{sp.netloc}{base_dir}/{location}'


class DriveModelDownloader:
    """Manages model downloads directly into Google Drive without using local VPS/phone disk."""

    def __init__(
        self,
        db,
        drive,
        runtime_getter,
        llm_runtime_getter,
        emit=lambda *args: None,
        data_dir: Path | str | None = None,
        *,
        allow_private_urls: bool = False,
        chunk_size: int | None = None,
    ):
        self.db = db
        self.drive = drive
        self.runtime_getter = runtime_getter
        self.llm_runtime_getter = llm_runtime_getter
        self.emit = emit
        self.data_dir = Path(data_dir or '.')
        self.jobs_path = self.data_dir / 'model_downloads.json'
        self.allow_private_urls = allow_private_urls
        resolved_chunk = _resolve_default_chunk_bytes() if chunk_size is None else int(chunk_size)
        if resolved_chunk <= 0 or resolved_chunk % CHUNK_ALIGNMENT != 0:
            raise ValueError('chunk_size must be a positive multiple of 256 KiB')
        self.chunk_size = resolved_chunk

        colab_concurrency = max(1, min(8, int(os.environ.get('DRAWING_COLAB_CONCURRENCY') or 4)))
        self._server_sem = asyncio.Semaphore(2)
        self._colab_sem = asyncio.Semaphore(colab_concurrency)
        self._tasks: dict[str, asyncio.Task] = {}
        self._cancels: dict[str, asyncio.Event] = {}
        self._secrets: dict[str, dict[str, str]] = {}
        self._jobs: dict[str, dict] = {}
        self._last_persist_at: dict[str, float] = {}
        self._load_jobs()

    def _load_jobs(self):
        if not self.jobs_path.is_file():
            return
        try:
            rows = json.loads(self.jobs_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            rows = []
        if not isinstance(rows, list):
            return
        changed = False
        for row in rows[:MAX_STORED_JOBS]:
            if not isinstance(row, dict) or not row.get('id'):
                continue
            if row.get('status') in {'queued', 'probing', 'downloading', 'uploading'}:
                row = {
                    **row,
                    'status': 'error',
                    'error': '服务已重启，下载任务中断（可点击重试继续）',
                    'updated_at': time.time(),
                }
                changed = True
            self._jobs[row['id']] = row
        if changed:
            self._persist()

    def _persist(self):
        ordered = sorted(self._jobs.values(), key=lambda x: float(x.get('created_at') or 0), reverse=True)[:MAX_STORED_JOBS]
        self._jobs = {row['id']: row for row in ordered}
        private_json(self.jobs_path, ordered)

    def list_jobs(self) -> list[dict]:
        return sorted(self._jobs.values(), key=lambda x: float(x.get('created_at') or 0), reverse=True)

    def get_job(self, job_id: str) -> dict | None:
        row = self._jobs.get(job_id)
        return dict(row) if row else None

    def _emit_job(self, job: dict):
        res = self.emit('model_downloads', dict(job))
        if inspect.isawaitable(res):
            asyncio.create_task(res)

    def _update_job(self, job_id: str, *, persist: bool | None = None, **patch) -> dict:
        row = self._jobs.get(job_id)
        if not row:
            return {}
        now = time.time()
        prev_status = row.get('status')
        updated = {**row, **patch, 'updated_at': now}
        total = int(updated.get('total_bytes') or 0)
        done = int(updated.get('downloaded_bytes') or 0)
        if total > 0:
            updated['progress'] = round(min(100.0, (100.0 * done) / total), 2)
        elif updated.get('status') == 'completed':
            updated['progress'] = 100.0
        self._jobs[job_id] = updated
        should_persist = (
            persist
            if persist is not None
            else (
                updated.get('status') != prev_status
                or updated.get('status') in {'completed', 'error', 'cancelled'}
                or (now - self._last_persist_at.get(job_id, 0.0)) >= PROGRESS_PERSIST_INTERVAL_SEC
            )
        )
        if should_persist:
            self._persist()
            self._last_persist_at[job_id] = now
        self._emit_job(updated)
        return dict(updated)

    def _active_colab_for_kind(self, kind: str):
        draw_rt = self.runtime_getter() if callable(self.runtime_getter) else None
        llm_rt = self.llm_runtime_getter() if callable(self.llm_runtime_getter) else None
        draw_ready = bool(draw_rt and getattr(draw_rt, 'handle', {}).get('state') == 'ready')
        llm_ready = bool(llm_rt and getattr(llm_rt, 'handle', {}).get('state') == 'ready')
        if kind == 'llm':
            if llm_ready:
                return llm_rt, 'llm'
            if draw_ready:
                return draw_rt, 'draw'
            return None, ''
        if draw_ready:
            return draw_rt, 'draw'
        if llm_ready:
            return llm_rt, 'llm'
        return None, ''

    def _resolve_mode(self, requested_mode: str | None, kind: str) -> tuple[str, object | None, str]:
        req = str(requested_mode or 'auto').strip().lower()
        if req not in {'auto', 'server', 'colab'}:
            raise AdapterError('传输模式仅支持 auto、server 或 colab')
        rt, scope = self._active_colab_for_kind(kind)
        if req == 'server':
            return 'server', None, ''
        if req == 'colab':
            if rt is None:
                raise AdapterError('当前没有处于就绪 (ready) 状态的 Colab 运行时，无法使用 Colab 机房直传')
            return 'colab', rt, scope
        if rt is not None:
            return 'colab', rt, scope
        return 'server', None, ''

    def _register_drive_model(self, job: dict, drive_row: dict, *, actual_sha256: str = '', gpu_cached: bool = False, gpu_path: str = ''):
        if not drive_row or not drive_row.get('id'):
            return None
        file_id = drive_row['id']
        filename = drive_row.get('name') or job['filename']
        kind = job['kind']
        existing = self.db.get('models', file_id) or {}
        record = {
            **existing,
            'id': file_id,
            'drive_file_id': file_id,
            'file_id': file_id,
            'name': filename,
            'filename': filename,
            'kind': kind,
            'type': kind,
            'size': int(drive_row.get('size') or job.get('downloaded_bytes') or job.get('total_bytes') or 0),
            'modified_at': drive_row.get('modifiedTime'),
            'modified_time': drive_row.get('modifiedTime'),
            'md5': drive_row.get('md5Checksum'),
            'sha256': actual_sha256 or drive_row.get('sha256Checksum') or existing.get('sha256'),
            'drive_path': f'DrawingStudio/models/{kind}/{filename}',
            'status': 'ready' if gpu_cached else existing.get('status', 'drive'),
            'stage': 'ready' if gpu_cached else existing.get('stage', 'drive'),
            'gpu_path': gpu_path if gpu_cached else existing.get('gpu_path'),
            'family': existing.get('family') or job.get('family') or '',
            'notes': existing.get('notes') or job.get('notes') or '',
        }
        saved = self.db.save('models', record)
        res = self.emit('models', [saved])
        if inspect.isawaitable(res):
            asyncio.create_task(res)
        return saved

    def _enqueue_spec(self, spec: dict, *, hf_token: str = '', civitai_token: str = '') -> dict:
        if not self.drive or not self.drive.is_configured():
            raise AdapterError('Google Drive OAuth 尚未配置或授权，请先在右上角「设置」连接 Drive')

        mode, _, target_scope = self._resolve_mode(spec.get('mode'), spec['kind'])
        validate_remote_url(
            spec['url'],
            allow_private=self.allow_private_urls,
            resolve_dns=(mode != 'colab'),
        )
        filename = _validate_filename(spec['filename']) if spec.get('filename') else ''
        if not filename and spec.get('source_type') != 'civitai':
            raise AdapterError('无法从链接推断模型文件名，请显式填写 filename（需含扩展名）')

        # Deduplicate already-running job for same kind+filename
        for existing in self._jobs.values():
            if (
                existing.get('status') in {'queued', 'probing', 'downloading', 'uploading'}
                and existing.get('kind') == spec['kind']
                and existing.get('filename') == (filename or spec.get('url'))
            ):
                return dict(existing)

        job_id = 'dl_' + uuid.uuid4().hex[:12]
        job = {
            'id': job_id,
            'catalog_id': spec.get('catalog_id') or '',
            'name': spec.get('name') or filename or spec['url'],
            'filename': filename or spec.get('fallback_name') or 'model.safetensors',
            'filename_from_header': not bool(filename),
            'kind': spec['kind'],
            'family': spec.get('family') or '',
            'notes': spec.get('notes') or '',
            'source_type': spec.get('source_type') or 'url',
            'url': spec['url'],
            'mode': mode,
            'requested_mode': spec.get('mode') or 'auto',
            'colab_scope': target_scope,
            'also_cache_gpu': bool(spec.get('also_cache_gpu') and mode == 'colab' and target_scope == 'draw' and spec['kind'] != 'llm'),
            'skip_existing': bool(spec.get('skip_existing', True)),
            'expected_sha256': str(spec.get('sha256') or '').lower(),
            'approx_gb': float(spec.get('approx_gb') or 0.0),
            'status': 'queued',
            'downloaded_bytes': 0,
            'total_bytes': int((float(spec.get('approx_gb') or 0.0) * (1024 ** 3))) if spec.get('approx_gb') else 0,
            'progress': 0.0,
            'speed_bps': 0,
            'eta_seconds': None,
            'skipped': False,
            'error': None,
            'drive_file_id': None,
            'created_at': time.time(),
            'updated_at': time.time(),
        }
        self._jobs[job_id] = job
        self._secrets[job_id] = {
            'hf_token': str(hf_token or '').strip(),
            'civitai_token': str(civitai_token or '').strip(),
        }
        self._cancels[job_id] = asyncio.Event()
        self._persist()
        self._emit_job(job)

        task = asyncio.create_task(self._execute_job(job_id), name=f'drive-dl-{job_id}')
        self._tasks[job_id] = task
        return dict(job)

    async def enqueue(self, payload: dict, *, workflows_store=None) -> dict:
        body = payload if isinstance(payload, dict) else {}
        mode = body.get('mode', 'auto')
        use_hf_mirror = bool(body.get('use_hf_mirror'))
        hf_endpoint = body.get('hf_endpoint') or (None if not use_hf_mirror else 'https://hf-mirror.com')
        if hf_endpoint:
            hf_endpoint = normalize_hf_endpoint(hf_endpoint, use_mirror=use_hf_mirror)
        hf_token = str(body.get('hf_token') or '').strip()
        civitai_token = str(body.get('civitai_token') or '').strip()
        also_cache_gpu = bool(body.get('also_cache_gpu', True))
        skip_existing = bool(body.get('skip_existing', True))

        specs: list[dict] = []
        manual: list[dict] = []

        if body.get('pack_id'):
            pack = get_pack(body['pack_id'])
            if not pack:
                raise AdapterError(f'未知的模型套装：{body["pack_id"]}')
            for mid in pack['model_ids']:
                item = lookup_catalog_model(mid)
                if item:
                    specs.append(self._spec_from_catalog(item, hf_endpoint=hf_endpoint, use_hf_mirror=use_hf_mirror))

        if body.get('workflow_id'):
            if workflows_store is None:
                raise AdapterError('工作流存储未初始化')
            wf = workflows_store.get(body['workflow_id'])
            if not wf:
                raise AdapterError(f'工作流不存在：{body["workflow_id"]}')
            res = resolve_workflow_downloads(wf, self.db.list('models'))
            for item in res['downloadable']:
                specs.append(self._spec_from_catalog(item, hf_endpoint=hf_endpoint, use_hf_mirror=use_hf_mirror))
            manual = res['manual']

        for cid in (body.get('catalog_ids') or []):
            item = lookup_catalog_model(cid)
            if not item:
                raise AdapterError(f'目录中未找到模型：{cid}')
            specs.append(self._spec_from_catalog(item, hf_endpoint=hf_endpoint, use_hf_mirror=use_hf_mirror))

        if body.get('url'):
            parsed = parse_model_source_url(body['url'], hf_endpoint=hf_endpoint, use_mirror=use_hf_mirror)
            kind = _normalize_kind(body.get('kind') or parsed['kind'])
            filename = str(body.get('filename') or parsed['filename'] or '').strip()
            specs.append({
                'catalog_id': '',
                'name': body.get('name') or filename or parsed['url'],
                'filename': filename,
                'fallback_name': parsed.get('filename') or '',
                'kind': kind,
                'source_type': parsed['source_type'],
                'url': parsed['url'],
                'sha256': body.get('sha256') or '',
            })
        elif body.get('repo_id') and (body.get('repo_path') or body.get('filename')):
            repo_id = str(body['repo_id']).strip()
            repo_path = str(body.get('repo_path') or body.get('filename')).strip()
            rev = str(body.get('revision') or 'main').strip() or 'main'
            filename = str(body.get('filename') or PurePosixPath(repo_path).name).strip()
            kind = _normalize_kind(body.get('kind') or ('llm' if filename.lower().endswith(('.gguf', '.ninfer')) else 'checkpoints'))
            specs.append({
                'catalog_id': '',
                'name': body.get('name') or filename,
                'filename': filename,
                'kind': kind,
                'source_type': 'huggingface',
                'url': hf_resolve_url(repo_id, repo_path, revision=rev, hf_endpoint=hf_endpoint, use_mirror=use_hf_mirror),
                'sha256': body.get('sha256') or '',
            })

        if not specs and not manual:
            raise AdapterError('请指定 catalog_ids、pack_id、workflow_id 或自定义下载链接')

        dedup_specs = []
        seen_keys = set()
        for sp in specs:
            sp_kind = _normalize_kind(sp['kind'])
            sp['kind'] = sp_kind
            sp['mode'] = mode
            sp['also_cache_gpu'] = also_cache_gpu
            sp['skip_existing'] = skip_existing
            key = (sp_kind, sp.get('filename') or sp['url'])
            if key not in seen_keys:
                seen_keys.add(key)
                dedup_specs.append(sp)

        jobs = [self._enqueue_spec(sp, hf_token=hf_token, civitai_token=civitai_token) for sp in dedup_specs]
        return {'jobs': jobs, 'skipped': [], 'manual': manual}

    def _spec_from_catalog(self, item: dict, *, hf_endpoint: str | None = None, use_hf_mirror: bool = False) -> dict:
        url = item['url']
        if item.get('source_type') == 'huggingface' and item.get('repo_id'):
            url = hf_resolve_url(
                item['repo_id'],
                item['repo_path'],
                revision=item.get('revision') or 'main',
                hf_endpoint=hf_endpoint,
                use_mirror=use_hf_mirror,
            )
        return {
            'catalog_id': item['id'],
            'name': item['name'],
            'filename': item['filename'],
            'kind': item['kind'],
            'family': item.get('family') or '',
            'notes': item.get('notes') or '',
            'source_type': item.get('source_type') or 'huggingface',
            'url': url,
            'sha256': item.get('sha256') or '',
            'approx_gb': float(item.get('approx_gb') or 0.0),
        }

    async def cancel(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if not job:
            raise AdapterError('下载任务不存在')
        ev = self._cancels.get(job_id)
        if ev:
            ev.set()
        if job.get('status') == 'queued':
            task = self._tasks.get(job_id)
            if task and not task.done():
                task.cancel()
            return self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0, eta_seconds=None)
        return dict(job)

    async def retry(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if not job:
            raise AdapterError('下载任务不存在')
        if job.get('status') in {'queued', 'probing', 'downloading', 'uploading'}:
            return dict(job)
        new_spec = {
            'catalog_id': job.get('catalog_id') or '',
            'name': job.get('name') or job.get('filename'),
            'filename': job.get('filename'),
            'kind': job.get('kind'),
            'family': job.get('family') or '',
            'notes': job.get('notes') or '',
            'source_type': job.get('source_type') or 'url',
            'url': job['url'],
            'mode': job.get('requested_mode') or 'auto',
            'also_cache_gpu': job.get('also_cache_gpu', True),
            'skip_existing': job.get('skip_existing', True),
            'sha256': job.get('expected_sha256') or '',
            'approx_gb': job.get('approx_gb') or 0.0,
        }
        return self._enqueue_spec(new_spec)

    def delete_job(self, job_id: str) -> dict:
        if job_id == 'completed':
            removed = [
                jid for jid, row in list(self._jobs.items())
                if row.get('status') in {'completed', 'error', 'cancelled'}
            ]
            for jid in removed:
                self._jobs.pop(jid, None)
                self._secrets.pop(jid, None)
                self._cancels.pop(jid, None)
            self._persist()
            return {'ok': True, 'removed': len(removed)}
        job = self._jobs.get(job_id)
        if not job:
            raise AdapterError('下载任务不存在')
        if job.get('status') in {'queued', 'probing', 'downloading', 'uploading'}:
            raise AdapterError('运行中的下载任务请先取消后再删除')
        self._jobs.pop(job_id, None)
        self._secrets.pop(job_id, None)
        self._cancels.pop(job_id, None)
        self._persist()
        return {'ok': True, 'removed': 1}

    async def shutdown(self):
        for ev in self._cancels.values():
            ev.set()
        for task in tuple(self._tasks.values()):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def _execute_job(self, job_id: str):
        try:
            job = self._jobs.get(job_id)
            if not job:
                return
            if job.get('mode') == 'colab':
                await self._run_colab_job(job_id)
            else:
                await self._run_server_job(job_id)
        except asyncio.CancelledError:
            cur = self._jobs.get(job_id)
            if cur and cur.get('status') not in {'completed', 'error', 'cancelled'}:
                self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0, eta_seconds=None)
        except Exception as exc:
            log.warning('Drive download job %s failed: %s', job_id, exc)
            self._update_job(job_id, status='error', error=str(exc), speed_bps=0, eta_seconds=None)
        finally:
            self._secrets.pop(job_id, None)
            self._tasks.pop(job_id, None)
            self._cancels.pop(job_id, None)
            self._last_persist_at.pop(job_id, None)

    async def _resolve_final_upstream(self, client: httpx.AsyncClient, url: str, *, method: str, secrets: dict[str, str], offset: int = 0):
        cur = url
        for _ in range(MAX_REDIRECTS + 1):
            validate_remote_url(cur, allow_private=self.allow_private_urls)
            hdrs = _upstream_headers(
                cur,
                hf_token=secrets.get('hf_token', ''),
                civitai_token=secrets.get('civitai_token', ''),
                offset=offset if method == 'GET' else 0,
            )
            if method == 'GET':
                req = client.build_request('GET', cur, headers=hdrs)
                resp = await client.send(req, stream=True)
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get('location'):
                    loc = resp.headers['location']
                    await resp.aclose()
                    cur = _resolve_redirect_url(cur, loc)
                    continue
                return cur, resp
            resp = await client.head(cur, headers=hdrs, follow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get('location'):
                cur = _resolve_redirect_url(cur, resp.headers['location'])
                continue
            return cur, resp
        raise AdapterError('上游下载重定向次数过多')

    async def _drive_put_chunk(
        self,
        upload_url: str,
        data_view: memoryview | bytes,
        length: int,
        *,
        content_range: str,
        mime: str,
        drive_client: httpx.AsyncClient | None = None,
    ):
        if hasattr(self.drive, 'upload_chunk'):
            raw = bytes(data_view[:length]) if length else b''
            return await self.drive.upload_chunk(upload_url, raw, content_range=content_range, mime=mime)

        if not hasattr(self.drive, 'oauth'):
            raw = bytes(data_view[:length]) if length else b''
            for attempt in range(4):
                try:
                    return await self.drive._request(
                        'PUT',
                        upload_url,
                        content=raw,
                        headers={'Content-Type': mime, 'Content-Range': content_range},
                    )
                except AdapterError:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 ** attempt)

        host = (urlsplit(upload_url).hostname or '').lower()
        if host not in _DRIVE_UPLOAD_HOSTS:
            raise AdapterError('拒绝非Google Drive传输地址')

        token = await self.drive.oauth.token()
        own_client = drive_client is None
        client = drive_client or httpx.AsyncClient(timeout=httpx.Timeout(30, write=180, read=180), follow_redirects=False)
        try:
            for attempt in range(4):
                body = _iter_memoryview_slices(data_view, length) if length else b''
                try:
                    r = await client.put(
                        upload_url,
                        content=body,
                        headers={
                            'Authorization': 'Bearer ' + token,
                            'Content-Type': mime,
                            'Content-Range': content_range,
                            'Content-Length': str(length),
                        },
                    )
                except httpx.HTTPError:
                    if attempt == 3:
                        raise AdapterError('Drive 流式上传网络中断') from None
                    await asyncio.sleep(2 ** attempt)
                    continue
                if r.status_code == 401 and attempt < 3:
                    token = await self.drive.oauth.token(force=True)
                    continue
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    await asyncio.sleep(2 ** attempt)
                    continue
                if r.status_code >= 400:
                    raise AdapterError(f'Drive请求失败（HTTP {r.status_code}），检查授权范围和文件归属')
                return r
            raise AdapterError('Drive重试耗尽')
        finally:
            if own_client:
                await client.aclose()

    async def _query_drive_offset(
        self,
        upload_url: str,
        total_size: int | None,
        *,
        drive_client: httpx.AsyncClient | None = None,
    ) -> tuple[int, dict | None]:
        cr = f'bytes */{total_size}' if total_size else 'bytes */*'
        if hasattr(self.drive, 'oauth') and drive_client is not None:
            host = (urlsplit(upload_url).hostname or '').lower()
            if host not in _DRIVE_UPLOAD_HOSTS:
                raise AdapterError('拒绝非Google Drive传输地址')
            token = await self.drive.oauth.token()
            try:
                r = await drive_client.put(
                    upload_url,
                    content=b'',
                    headers={'Authorization': 'Bearer ' + token, 'Content-Range': cr, 'Content-Length': '0'},
                )
            except httpx.HTTPError:
                raise AdapterError('Drive 断点偏移查询网络异常') from None
            if r.status_code == 401:
                token = await self.drive.oauth.token(force=True)
                r = await drive_client.put(
                    upload_url,
                    content=b'',
                    headers={'Authorization': 'Bearer ' + token, 'Content-Range': cr, 'Content-Length': '0'},
                )
        else:
            r = await self.drive._request('PUT', upload_url, content=b'', headers={'Content-Range': cr})
        if r.status_code in (200, 201):
            return int(total_size or 0), r.json()
        if r.status_code == 308:
            m = re.fullmatch(r'bytes=0-(\d+)', r.headers.get('range', ''))
            return (int(m.group(1)) + 1 if m else 0), None
        raise AdapterError(f'Drive 断点偏移查询失败（HTTP {r.status_code}）')

    async def _run_server_job(self, job_id: str):
        cancel_ev = self._cancels[job_id]
        secrets = dict(self._secrets.get(job_id) or {})

        async with self._server_sem:
            if cancel_ev.is_set():
                self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0)
                return

            job = self._update_job(job_id, status='probing', error=None)
            folders = await self.drive.folders()
            folder_id = folders[job['kind']]

            total_bytes = 0
            filename = job['filename']
            probe_url = job['url']

            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=120), follow_redirects=False) as client:
                try:
                    probe_url, head_resp = await self._resolve_final_upstream(
                        client, job['url'], method='HEAD', secrets=secrets
                    )
                    if head_resp.status_code == 200:
                        cl = head_resp.headers.get('content-length')
                        if cl and cl.isdigit():
                            total_bytes = int(cl)
                        if job.get('filename_from_header'):
                            cd_name = _filename_from_content_disposition(head_resp.headers.get('content-disposition'))
                            if cd_name:
                                filename = _validate_filename(cd_name)
                    elif head_resp.status_code in (403, 405, 501):
                        # Signed presigned URLs (e.g. B2/R2) may restrict HEAD; peek with GET Range=0-0
                        _, probe_get = await self._resolve_final_upstream(
                            client, job['url'], method='GET', secrets=secrets, offset=0
                        )
                        try:
                            if probe_get.status_code in (200, 206):
                                cl = probe_get.headers.get('content-length')
                                if cl and cl.isdigit() and probe_get.status_code == 200:
                                    total_bytes = int(cl)
                                if job.get('filename_from_header'):
                                    cd_name = _filename_from_content_disposition(probe_get.headers.get('content-disposition'))
                                    if cd_name:
                                        filename = _validate_filename(cd_name)
                        finally:
                            await probe_get.aclose()
                except httpx.HTTPError:
                    pass

            if not job.get('filename_from_header') or filename != job['filename']:
                filename = _validate_filename(filename)

            if job.get('skip_existing', True):
                existing_rows = await self.drive.find_in_folder(folder_id, filename)
                for er in existing_rows:
                    esize = int(er.get('size') or 0)
                    if (total_bytes > 0 and esize == total_bytes) or (total_bytes == 0 and esize > 0):
                        self._register_drive_model({**job, 'filename': filename}, er)
                        self._update_job(
                            job_id,
                            filename=filename,
                            status='completed',
                            skipped=True,
                            downloaded_bytes=esize,
                            total_bytes=esize,
                            progress=100.0,
                            speed_bps=0,
                            eta_seconds=0,
                            drive_file_id=er.get('id'),
                        )
                        return

            mime = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
            upload_url = await self.drive.create_resumable_session(
                folder_id,
                filename,
                total_size=total_bytes if total_bytes > 0 else None,
                mime=mime,
            )

            self._update_job(
                job_id,
                filename=filename,
                status='downloading',
                total_bytes=total_bytes or job.get('total_bytes') or 0,
            )

            sha = hashlib.sha256()
            uploaded_offset = 0
            started_at = time.monotonic()
            last_emit_at = started_at
            drive_row = None

            stage = bytearray(self.chunk_size)
            mv = memoryview(stage)
            filled = 0

            drive_client = (
                httpx.AsyncClient(timeout=httpx.Timeout(30, write=180, read=180), follow_redirects=False)
                if (hasattr(self.drive, 'oauth') and not hasattr(self.drive, 'upload_chunk'))
                else None
            )

            try:
                for attempt in range(5):
                    if cancel_ev.is_set():
                        self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0)
                        return

                    resp = None
                    try:
                        async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=180), follow_redirects=False) as client:
                            _, resp = await self._resolve_final_upstream(
                                client, job['url'], method='GET', secrets=secrets, offset=uploaded_offset
                            )
                            if resp.status_code not in (200, 206):
                                code = resp.status_code
                                await resp.aclose()
                                if code in (429, 500, 502, 503, 504) and attempt < 4:
                                    await asyncio.sleep(2 ** attempt)
                                    continue
                                raise AdapterError(f'上游模型下载失败（HTTP {code}）')

                            if resp.status_code == 200 and uploaded_offset > 0:
                                # Server ignored Range; restart clean Drive session at 0
                                uploaded_offset = 0
                                filled = 0
                                sha = hashlib.sha256()
                                upload_url = await self.drive.create_resumable_session(
                                    folder_id, filename, total_size=total_bytes if total_bytes > 0 else None, mime=mime
                                )

                            if not total_bytes:
                                if resp.status_code == 206:
                                    m_cr = re.search(r'/(\d+)$', resp.headers.get('content-range', ''))
                                    if m_cr:
                                        total_bytes = int(m_cr.group(1))
                                elif resp.headers.get('content-length') and resp.headers['content-length'].isdigit():
                                    total_bytes = int(resp.headers['content-length'])

                            async for piece in resp.aiter_bytes(STREAM_READ_PIECE_BYTES):
                                if cancel_ev.is_set():
                                    await resp.aclose()
                                    self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0)
                                    return
                                if not piece:
                                    continue
                                p_view = memoryview(piece)
                                p_pos = 0
                                p_len = len(piece)
                                while p_pos < p_len:
                                    take = min(self.chunk_size - filled, p_len - p_pos)
                                    mv[filled:filled + take] = p_view[p_pos:p_pos + take]
                                    filled += take
                                    p_pos += take
                                    if filled == self.chunk_size:
                                        is_exact_end = bool(total_bytes > 0 and uploaded_offset + filled == total_bytes)
                                        cr_total = str(total_bytes) if (total_bytes > 0 or is_exact_end) else '*'
                                        cr = f'bytes {uploaded_offset}-{uploaded_offset + filled - 1}/{cr_total}'
                                        prev_offset = uploaded_offset
                                        pr = await self._drive_put_chunk(
                                            upload_url,
                                            mv,
                                            filled,
                                            content_range=cr,
                                            mime=mime,
                                            drive_client=drive_client,
                                        )
                                        if pr.status_code in (200, 201):
                                            drive_row = pr.json()
                                            uploaded_offset += filled
                                        elif pr.status_code == 308:
                                            rng = re.fullmatch(r'bytes=0-(\d+)', pr.headers.get('range', ''))
                                            uploaded_offset = int(rng.group(1)) + 1 if rng else uploaded_offset + filled
                                        else:
                                            raise AdapterError(f'Drive 流式上传异常（HTTP {pr.status_code}）')

                                        committed = uploaded_offset - prev_offset
                                        if committed > 0:
                                            sha.update(mv[:committed])
                                        if 0 <= committed < filled:
                                            rem = filled - committed
                                            stage[:rem] = stage[committed:filled]
                                            filled = rem
                                        else:
                                            filled = 0

                                        now_t = time.monotonic()
                                        if now_t - last_emit_at >= 0.8 or is_exact_end:
                                            elapsed = max(0.05, now_t - started_at)
                                            speed = int(uploaded_offset / elapsed)
                                            eta = int((total_bytes - uploaded_offset) / speed) if (total_bytes > uploaded_offset and speed > 0) else None
                                            self._update_job(
                                                job_id,
                                                status='downloading',
                                                downloaded_bytes=uploaded_offset,
                                                total_bytes=total_bytes,
                                                speed_bps=speed,
                                                eta_seconds=eta,
                                            )
                                            last_emit_at = now_t
                                p_view.release()

                            await resp.aclose()
                            if cancel_ev.is_set():
                                self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0)
                                return

                            if filled > 0:
                                final_size = total_bytes if total_bytes > 0 else (uploaded_offset + filled)
                                cr = f'bytes {uploaded_offset}-{uploaded_offset + filled - 1}/{final_size}'
                                self._update_job(job_id, status='uploading', downloaded_bytes=uploaded_offset, total_bytes=final_size)
                                prev_offset = uploaded_offset
                                pr = await self._drive_put_chunk(
                                    upload_url,
                                    mv,
                                    filled,
                                    content_range=cr,
                                    mime=mime,
                                    drive_client=drive_client,
                                )
                                if pr.status_code not in (200, 201):
                                    raise AdapterError(f'Drive 最终分片确认失败（HTTP {pr.status_code}）')
                                drive_row = pr.json()
                                sha.update(mv[:filled])
                                uploaded_offset = prev_offset + filled
                                filled = 0
                            elif drive_row is None:
                                final_total = total_bytes if total_bytes > 0 else uploaded_offset
                                pr = await self._drive_put_chunk(
                                    upload_url,
                                    mv,
                                    0,
                                    content_range=f'bytes */{final_total}',
                                    mime=mime,
                                    drive_client=drive_client,
                                )
                                if pr.status_code not in (200, 201):
                                    raise AdapterError(f'Drive 上传未完成确认（HTTP {pr.status_code}）')
                                drive_row = pr.json()
                        break
                    except (httpx.HTTPError, AdapterError) as exc:
                        if resp is not None:
                            await resp.aclose()
                        if attempt >= 4 or cancel_ev.is_set():
                            raise
                        filled = 0
                        try:
                            confirmed, finished_row = await self._query_drive_offset(
                                upload_url, total_bytes or None, drive_client=drive_client
                            )
                            if finished_row is not None:
                                drive_row = finished_row
                                uploaded_offset = int(finished_row.get('size') or uploaded_offset)
                                break
                            if confirmed != uploaded_offset:
                                uploaded_offset = confirmed
                        except AdapterError:
                            pass
                        await asyncio.sleep(2 ** attempt)
            finally:
                mv.release()
                del stage
                if drive_client is not None:
                    await drive_client.aclose()
                _trim_process_memory()

            actual_sha = sha.hexdigest()
            expected_sha = job.get('expected_sha256') or ''
            if expected_sha and actual_sha.lower() != expected_sha.lower():
                if drive_row and drive_row.get('id'):
                    try:
                        await self.drive.trash(drive_row['id'])
                    except Exception:
                        pass
                raise AdapterError(f'模型 SHA-256 校验失败（{actual_sha[:16]} != {expected_sha[:16]}），已移除损坏文件')

            self._register_drive_model({**job, 'filename': filename, 'downloaded_bytes': uploaded_offset}, drive_row, actual_sha256=actual_sha)
            final_size = int((drive_row or {}).get('size') or uploaded_offset)
            self._update_job(
                job_id,
                filename=filename,
                status='completed',
                downloaded_bytes=final_size,
                total_bytes=final_size,
                progress=100.0,
                speed_bps=0,
                eta_seconds=0,
                sha256=actual_sha,
                drive_file_id=(drive_row or {}).get('id'),
            )

    async def _run_colab_job(self, job_id: str):
        cancel_ev = self._cancels[job_id]
        secrets = dict(self._secrets.get(job_id) or {})

        async with self._colab_sem:
            if cancel_ev.is_set():
                self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0)
                return

            job = self._update_job(job_id, status='probing', error=None)
            rt, scope = self._active_colab_for_kind(job['kind'])
            if rt is None:
                # Fallback gracefully to server zero-disk streaming if Colab went offline before dequeuing
                await self._run_server_job(job_id)
                return

            folders = await self.drive.folders()
            folder_id = folders[job['kind']]
            drive_token = await self.drive.access_token()
            filename = _validate_filename(job['filename'])
            status_path = f'/tmp/ds_dl_{job_id}.json'
            gpu_path = f'/content/DrawingStudio/ComfyUI/models/{job["kind"]}/{filename}' if job.get('also_cache_gpu') and scope == 'draw' else ''

            worker_cfg = {
                'status_path': status_path,
                'url': job['url'],
                'filename': filename,
                'kind': job['kind'],
                'folder_id': folder_id,
                'drive_token': drive_token,
                'hf_token': secrets.get('hf_token', ''),
                'civitai_token': secrets.get('civitai_token', ''),
                'expected_sha256': job.get('expected_sha256') or '',
                'also_cache_gpu': bool(job.get('also_cache_gpu') and scope == 'draw'),
                'gpu_path': gpu_path,
                'skip_existing': bool(job.get('skip_existing', True)),
                'chunk_size': max(self.chunk_size, 64 * 1024 * 1024),
            }
            cfg_b64 = base64.b64encode(json.dumps(worker_cfg).encode('utf-8')).decode('ascii')
            script_b64 = base64.b64encode(COLAB_WORKER_SCRIPT.encode('utf-8')).decode('ascii')

            launch_code = (
                "import base64, subprocess\n"
                f"_code = base64.b64decode({script_b64!r})\n"
                f"_cfg = base64.b64decode({cfg_b64!r})\n"
                "p = subprocess.Popen(['python3', '-u', '-c', _code.decode('utf-8')], "
                "stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
                "start_new_session=True, close_fds=True)\n"
                "p.stdin.write(_cfg)\n"
                "p.stdin.close()\n"
                "print('DS_DL_PID:' + str(p.pid), flush=True)\n"
            )
            res = await rt.execute(launch_code, timeout=45)
            if res.get('executionError'):
                err = res['executionError']
                raise AdapterError(f'Colab 下载进程启动失败：{err.get("value") or err.get("name")}')
            pid_line = next((ln for ln in (res.get('stdout') or '').splitlines() if ln.startswith('DS_DL_PID:')), None)
            if not pid_line:
                raise AdapterError('Colab 下载进程未返回 PID')
            worker_pid = int(pid_line.split(':', 1)[1].strip())
            self._update_job(job_id, status='downloading')

            poll_code = (
                "import json, os\n"
                f"_p = {status_path!r}\n"
                "_data = {}\n"
                "if os.path.isfile(_p):\n"
                "    with open(_p, 'r', encoding='utf-8') as f: _data = json.load(f)\n"
                "print('DS_DL_STAT:' + json.dumps(_data, ensure_ascii=False))\n"
            )
            poll_failures = 0
            while True:
                if cancel_ev.is_set():
                    try:
                        await rt.execute(
                            f"import os, signal\ntry:\n os.kill({worker_pid}, signal.SIGTERM)\nexcept OSError: pass\n",
                            timeout=15,
                        )
                    except Exception:
                        pass
                    self._update_job(job_id, status='cancelled', error='下载已取消', speed_bps=0, eta_seconds=None)
                    return

                await asyncio.sleep(3.0)
                try:
                    st_res = await rt.execute(poll_code, timeout=25, activity=False)
                    poll_failures = 0
                except Exception:
                    poll_failures += 1
                    if poll_failures >= 4:
                        raise
                    await asyncio.sleep(min(6.0, 1.5 * poll_failures))
                    continue
                st_line = next((ln for ln in (st_res.get('stdout') or '').splitlines() if ln.startswith('DS_DL_STAT:')), None)
                if not st_line:
                    continue
                info = json.loads(st_line[len('DS_DL_STAT:'):])
                st = info.get('status')
                if st in ('probing', 'downloading') and hasattr(rt, 'touch_activity'):
                    rt.touch_activity(persist=False)
                done = int(info.get('downloaded_bytes') or 0)
                total = int(info.get('total_bytes') or 0)
                speed = int(info.get('speed_bps') or 0)
                eta = int((total - done) / speed) if (total > done and speed > 0) else None

                if st == 'completed':
                    drive_row = info.get('drive_row') or {}
                    self._register_drive_model(
                        {**job, 'filename': filename, 'downloaded_bytes': done},
                        drive_row,
                        actual_sha256=str(info.get('sha256') or ''),
                        gpu_cached=bool(info.get('gpu_cached')),
                        gpu_path=str(info.get('gpu_path') or ''),
                    )
                    self._update_job(
                        job_id,
                        status='completed',
                        skipped=bool(info.get('skipped')),
                        downloaded_bytes=int(drive_row.get('size') or done),
                        total_bytes=int(drive_row.get('size') or total or done),
                        progress=100.0,
                        speed_bps=0,
                        eta_seconds=0,
                        sha256=str(info.get('sha256') or ''),
                        drive_file_id=drive_row.get('id'),
                    )
                    try:
                        await rt.execute(f"import os\ntry:\n os.unlink({status_path!r})\nexcept OSError: pass\n", timeout=10)
                    except Exception:
                        pass
                    return
                if st == 'cancelled':
                    self._update_job(job_id, status='cancelled', error=info.get('error') or '下载已取消', speed_bps=0, eta_seconds=None)
                    return
                if st == 'error':
                    raise AdapterError(info.get('error') or 'Colab 传输异常')

                self._update_job(
                    job_id,
                    status=st or 'downloading',
                    downloaded_bytes=done,
                    total_bytes=total,
                    speed_bps=speed,
                    eta_seconds=eta,
                )
