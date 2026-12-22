"""Executed inside the Colab Jupyter kernel for LLM serving (llama-server & ninfer-serve, loopback only)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

LLM_ROOT = Path('/content/DrawingStudioLLM')
BIN_DIR = LLM_ROOT / 'bin'
MODELS_DIR = LLM_ROOT / 'models'
STATE_FILE = LLM_ROOT / 'process.json'
LOG_FILE = LLM_ROOT / 'llama-server.log'
NINFER_LOG_FILE = LLM_ROOT / 'ninfer-serve.log'
FRPC_LOG_FILE = LLM_ROOT / 'frpc-llm.log'
LLM_PORT = 18080
ASR_PORT = 8782
ASR_PKGS_DIR = LLM_ROOT / 'asr_pkgs'
ASR_SERVER_SCRIPT = LLM_ROOT / 'asr_server.py'
ASR_STATE_FILE = LLM_ROOT / 'asr_process.json'
ASR_LOG_FILE = LLM_ROOT / 'asr-server.log'
ASR_DEFAULT_MODEL = 'Qwen/Qwen3-ASR-0.6B'
PINNED_LLAMA_TAG = 'b12948'

NINFER_SM89_TAG = 'rtx4090-v0.1.17'
NINFER_SM89_ASSET = 'ninfer-linux-x64-cuda12.9-sm89-1ba0fcecd245.tar.gz.001'
NINFER_SM89_URL = f'https://github.com/spk-c/ninfer-all-rtx4090/releases/download/{NINFER_SM89_TAG}/{NINFER_SM89_ASSET}'
NINFER_SM89_SHA256 = '5605a048110773116702b6901baace92952baeeb034633fbe7c4edb3ea6a77ce'
NINFER_G4_REPO = 'https://github.com/Neroued/ninfer.git'

FRPC_VERSION = '0.71.0'
FRPC_URL = f'https://github.com/fatedier/frp/releases/download/v{FRPC_VERSION}/frp_{FRPC_VERSION}_linux_amd64.tar.gz'

WIREPROXY_VERSION = '1.1.3'
WIREPROXY_URL = f'https://github.com/windtf/wireproxy/releases/download/v{WIREPROXY_VERSION}/wireproxy_linux_amd64.tar.gz'
WIREPROXY_DIR = LLM_ROOT / 'wireproxy'
WIREPROXY_STATE_FILE = WIREPROXY_DIR / 'state.json'
WIREPROXY_PORTS = (8090, 18080, 8782)

REPO_ID_RE = re.compile(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')


def validate_hf_repo_id(repo_id: str) -> str:
    value = str(repo_id or '').strip()
    if not value or '..' in value or not REPO_ID_RE.fullmatch(value):
        raise ValueError(f'无效的 Hugging Face 仓库名：{repo_id}')
    return value


def validate_safe_relpath(filename: str) -> str:
    raw = str(filename or '').strip()
    if not raw or raw.startswith(('/', '\\')) or '\\' in raw:
        raise ValueError(f'无效的模型文件名：{filename}')
    if any(ord(ch) < 32 for ch in raw):
        raise ValueError(f'模型文件名包含非法字符：{filename}')
    parts = [p for p in raw.split('/') if p != '']
    if not parts or any(p in {'.', '..'} for p in parts):
        raise ValueError(f'模型文件名不能包含路径穿越：{filename}')
    return '/'.join(parts)


def build_server_argv(binary: str | Path, model_path: str | Path, config: dict | None = None, mmproj_path: str | Path | None = None) -> list[str]:
    cfg = config if isinstance(config, dict) else {}
    alias = str(cfg.get('model_alias') or 'qwen3.8-27b-uncensored').strip() or 'qwen3.8-27b-uncensored'
    gpu_layers = str(cfg.get('gpu_layers') if cfg.get('gpu_layers') is not None else 999).strip()
    ctx_size = max(512, int(cfg.get('ctx_size') or 32768))
    parallel = max(1, min(16, int(cfg.get('parallel') or 2)))
    kv_type = str(cfg.get('kv_cache_type') or 'q8_0').strip() or 'q8_0'
    if kv_type not in {'f16', 'q8_0', 'q4_0'}:
        kv_type = 'q8_0'

    argv = [
        str(binary),
        '--host', '127.0.0.1',
        '--port', str(LLM_PORT),
        '--model', str(model_path),
        '--alias', alias,
        '--n-gpu-layers', gpu_layers,
        '--ctx-size', str(ctx_size),
        '--parallel', str(parallel),
        '--flash-attn', 'on',
        '--cache-type-k', kv_type,
        '--cache-type-v', kv_type,
        '--jinja',
    ]
    if cfg.get('enable_thinking') is False:
        argv.extend(['--reasoning-budget', '0'])
    if mmproj_path:
        argv.extend(['--mmproj', str(mmproj_path)])
    return argv


def write_ninfer_g4_toml(cfg: dict | None, dest: str | Path) -> Path:
    conf = cfg if isinstance(cfg, dict) else {}
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    alias = str(conf.get('model_alias') or 'qwen4-35b-a3b-uncensored').strip() or 'qwen4-35b-a3b-uncensored'
    ctx_size = max(4096, int(conf.get('ctx_size') or 524288))
    parallel = max(1, min(16, int(conf.get('parallel') or 12)))
    raw_kv = str(conf.get('kv_cache_type') or 'nvfp4').strip().lower()
    kv_dtype = raw_kv if raw_kv in {'nvfp4', 'fp8', 'int8', 'f16'} else 'nvfp4'
    draft_tokens = max(1, min(16, int(conf.get('draft_tokens') or 7)))
    vision = bool(conf.get('enable_vision', True))

    lines = [
        f'model_id = {json.dumps(alias)}',
        f'max_context = {ctx_size}',
        f'max_concurrency = {parallel}',
        'context_capacity = "auto"',
        f'kv_dtype = {json.dumps(kv_dtype)}',
        'swa_kv_dtype = "fp8"',
        'linear_state_dtype = "fp32"',
        'ple_placement = "auto"',
        f'draft_tokens = {draft_tokens}',
        'proposal_head = "optimized"',
        'prefix_reuse = true',
        f'vision = {"true" if vision else "false"}',
        '',
    ]
    out.write_text('\n'.join(lines), encoding='utf-8')
    return out


def build_ninfer_argv(
    binary: str | Path,
    model_path: str | Path,
    config: dict | None = None,
    *,
    aux_path: str | Path | None = None,
    config_toml: str | Path | None = None,
) -> list[str]:
    cfg = config if isinstance(config, dict) else {}
    profile = str(cfg.get('ninfer_profile') or 'l4_sm89').strip().lower()
    alias = str(cfg.get('model_alias') or 'qwen4-35b-a3b-uncensored').strip() or 'qwen4-35b-a3b-uncensored'
    ctx_size = max(4096, int(cfg.get('ctx_size') or (524288 if profile == 'g4_sm120a' else 262144)))
    parallel = max(1, min(16, int(cfg.get('parallel') or (12 if profile == 'g4_sm120a' else 2))))

    if profile == 'g4_sm120a' and config_toml:
        argv = [
            str(binary),
            str(model_path),
            '--config', str(config_toml),
            '--host', '127.0.0.1',
            '--port', str(LLM_PORT),
            '--cuda-graph',
            '--structured-output',
            '--recover-invariant-failures',
        ]
        if aux_path:
            argv.extend(['--ngram-table', str(aux_path)])
        return argv

    raw_kv = str(cfg.get('kv_cache_type') or 'int8').strip().lower()
    if raw_kv == 'f16':
        raw_kv = 'bf16'
    kv_dtype = raw_kv if raw_kv in {'int8', 'fp8', 'nvfp4', 'bf16'} else 'int8'
    draft_tokens = max(1, min(16, int(cfg.get('draft_tokens') or 6)))
    draft_min_p = float(cfg.get('draft_min_p') if cfg.get('draft_min_p') is not None else 0.6)
    expert_residency = str(cfg.get('expert_residency') or 'host').strip() or 'host'
    expert_cache_mib = max(0, int(cfg.get('expert_cache_mib') if cfg.get('expert_cache_mib') is not None else 11500))
    kv_resident = max(0, int(cfg.get('kv_resident') if cfg.get('kv_resident') is not None else 32768))
    host_cache_mib = max(512, int(cfg.get('host_cache_mib') if cfg.get('host_cache_mib') is not None else 4096))
    default_max_tokens = max(1024, int(cfg.get('default_max_tokens') or 16384))

    argv = [str(binary), str(model_path)]
    if aux_path:
        ngram_residency = str(cfg.get('ngram_residency') or 'ram').strip() or 'ram'
        argv.extend(['--ngram-table', str(aux_path), '--ngram-residency', ngram_residency])
    argv.extend([
        '--model-id', alias,
        '--host', '127.0.0.1',
        '--port', str(LLM_PORT),
        '--max-context', str(ctx_size),
        '--max-concurrency', str(parallel),
        '--prefill-chunk', str(int(cfg.get('prefill_chunk') or 1024)),
        '--spec', 'dflash2',
        '--draft-tokens', str(draft_tokens),
        '--draft-min-p', str(draft_min_p),
        '--expert-residency', expert_residency,
        '--expert-cache-mib', str(expert_cache_mib),
        '--expert-dma-share', 'auto',
        '--kv-dtype', kv_dtype,
        '--kv-resident', str(kv_resident),
    ])
    if cfg.get('enable_vision', True):
        argv.extend([
            '--vision',
            '--vision-residency', 'overlay',
            '--vision-max-merged', str(int(cfg.get('vision_max_merged') or 1024)),
        ])
    argv.extend([
        '--host-cache-mib', str(host_cache_mib),
        '--default-max-tokens', str(default_max_tokens),
        '--device-profile', 'auto',
        '--cuda-graph',
        '--structured-output',
        '--recover-invariant-failures',
    ])
    return argv


def _runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(BIN_DIR), '/usr/local/cuda/lib64', '/usr/local/cuda-12.8/lib64', '/usr/lib/x86_64-linux-gnu']
    if env.get('LD_LIBRARY_PATH'):
        paths.append(env['LD_LIBRARY_PATH'])
    env['LD_LIBRARY_PATH'] = ':'.join(p for p in paths if p)
    return env


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False
    try:
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if line.startswith('State:'):
                    if line.split(':', 1)[1].strip().startswith('Z'):
                        try:
                            os.waitpid(pid, getattr(os, 'WNOHANG', 1))
                        except OSError:
                            pass
                        return False
                    break
    except OSError:
        pass
    return True


def _kill_pid(pid: int):
    if not pid or not _alive(pid):
        return
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return
    if b'llama-server' not in cmd and b'ninfer-serve' not in cmd:
        raise RuntimeError('LLM 服务 PID 身份不符，拒绝终止未知进程')
    os.killpg(pid, signal.SIGTERM)
    for _ in range(40):
        if not _alive(pid):
            return
        time.sleep(0.25)
    if _alive(pid):
        os.killpg(pid, signal.SIGKILL)


def _kill_frpc_pid(pid: int):
    if not pid or not _alive(pid):
        return
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return
    if b'frpc' not in cmd:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            if not _alive(pid):
                return
            time.sleep(0.1)
        if _alive(pid):
            os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def _kill_asr_pid(pid: int):
    if not pid or not _alive(pid):
        return
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return
    if b'asr_server.py' not in cmd:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            if not _alive(pid):
                return
            time.sleep(0.1)
        if _alive(pid):
            os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def _stop_asr():
    if not ASR_STATE_FILE.exists():
        return
    try:
        asr_state = json.loads(ASR_STATE_FILE.read_text(encoding='utf-8'))
    except Exception:
        return
    asr_pid = asr_state.get('pid')
    if isinstance(asr_pid, int):
        _kill_asr_pid(asr_pid)


def _kill_wireproxy_pid(pid: int):
    if not pid or not _alive(pid):
        return
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:
        return
    if b'wireproxy' not in cmd and b'supervisor.py' not in cmd:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(20):
            if not _alive(pid):
                return
            time.sleep(0.1)
        if _alive(pid):
            os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def _stop_wireproxy():
    for state_candidate in (WIREPROXY_STATE_FILE, WIREPROXY_DIR / 'supervisor.pid'):
        if not state_candidate.is_file():
            continue
        try:
            raw_text = state_candidate.read_text(encoding='utf-8').strip()
            if raw_text.startswith('{'):
                wp_state = json.loads(raw_text)
                for key in ('supervisor_pid', 'wireproxy_pid'):
                    cand_pid = wp_state.get(key)
                    if isinstance(cand_pid, int):
                        _kill_wireproxy_pid(cand_pid)
            elif raw_text.isdigit():
                _kill_wireproxy_pid(int(raw_text))
        except Exception:
            continue


def _stop():
    _stop_asr()
    _stop_wireproxy()
    if not STATE_FILE.exists():
        return
    try:
        state = json.loads(STATE_FILE.read_text())
    except Exception:
        return
    pid = state.get('pid')
    if isinstance(pid, int):
        _kill_pid(pid)
    frpc_pid = state.get('frpc_pid')
    if isinstance(frpc_pid, int):
        _kill_frpc_pid(frpc_pid)


def _has_nvidia_gpu() -> bool:
    if not shutil.which('nvidia-smi'):
        return False
    try:
        res = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=10)
        return res.returncode == 0 and 'GPU ' in (res.stdout or '')
    except Exception:
        return False


def _binary_ok(binary: Path) -> bool:
    if not binary.is_file():
        return False
    env = _runtime_env()
    try:
        res = subprocess.run([str(binary), '--version'], env=env, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return False
        if _has_nvidia_gpu():
            if _needs_cudart(binary):
                return False
            devs = subprocess.run([str(binary), '--list-devices'], env=env, capture_output=True, text=True, timeout=20)
            out = (devs.stdout or '') + '\n' + (devs.stderr or '')
            if devs.returncode != 0 or 'CUDA' not in out:
                return False
        return True
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        while chunk := fp.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, headers: dict[str, str] | None = None):
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    with requests.get(url, headers=headers or {}, stream=True, timeout=(30, 300), allow_redirects=True) as r:
        r.raise_for_status()
        with part.open('wb') as f:
            for chunk in r.iter_content(4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    part.replace(dest)


DRIVE_PARALLEL_MIN_BYTES = 128 * 1024 * 1024
DRIVE_PARALLEL_CHUNK_BYTES = 64 * 1024 * 1024
DRIVE_PARALLEL_DEFAULT_WORKERS = 8
DRIVE_PARALLEL_MAX_WORKERS = 12


class _RangeNotSupportedError(RuntimeError):
    """Raised when an upstream endpoint ignores HTTP Range requests and returns HTTP 200."""


def _resolve_drive_workers() -> int:
    raw = str(os.environ.get('DRAWING_LLM_DRIVE_WORKERS') or DRIVE_PARALLEL_DEFAULT_WORKERS).strip()
    try:
        parsed = int(raw)
    except ValueError:
        parsed = DRIVE_PARALLEL_DEFAULT_WORKERS
    return max(1, min(DRIVE_PARALLEL_MAX_WORKERS, parsed))


def _download_drive_parallel_range(
    file_id: str,
    auth_headers: dict[str, str],
    part_path: Path,
    expected_size: int,
    *,
    workers: int,
    chunk_bytes: int = DRIVE_PARALLEL_CHUNK_BYTES,
) -> None:
    """Pull a large Drive file with concurrent HTTP Range workers via os.pwrite.

    Single-stream Drive downloads from Colab average ~15 MiB/s, which causes 30+ GiB
    NInfer bundles to hit the 600s bootstrap timeout; 8 concurrent Range streams saturate
    ~150 MiB/s and stay well within the budget.
    """
    import requests

    media_url = f'https://www.googleapis.com/drive/v3/files/{file_id}'
    byte_ranges = [
        (start, min(start + chunk_bytes - 1, expected_size - 1))
        for start in range(0, expected_size, chunk_bytes)
    ]
    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(fd, expected_size)

    completed_bytes = 0
    progress_lock = threading.Lock()
    started_at = time.monotonic()

    def fetch_slice(byte_range: tuple[int, int]) -> int:
        nonlocal completed_bytes
        start_byte, end_byte = byte_range
        slice_length = end_byte - start_byte + 1
        req_headers = {**auth_headers, 'Range': f'bytes={start_byte}-{end_byte}'}
        for attempt in range(5):
            try:
                resp = requests.get(
                    media_url,
                    params={'alt': 'media', 'supportsAllDrives': 'true'},
                    headers=req_headers,
                    timeout=(30, 180),
                )
                if resp.status_code == 200:
                    raise _RangeNotSupportedError('Drive media endpoint returned HTTP 200 instead of 206')
                if resp.status_code != 206:
                    if attempt < 4 and resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(2 ** attempt)
                        continue
                    resp.raise_for_status()
                slice_bytes = resp.content
                if len(slice_bytes) != slice_length:
                    raise RuntimeError(f'Range 长度不符: {len(slice_bytes)} != {slice_length}')
                os.pwrite(fd, slice_bytes, start_byte)
                with progress_lock:
                    completed_bytes += slice_length
                return slice_length
            except _RangeNotSupportedError:
                raise
            except Exception:
                if attempt >= 4:
                    raise
                time.sleep(2 ** attempt)
        return slice_length

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_slice, rng) for rng in byte_ranges]
            finished_slices = 0
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
                finished_slices += 1
                if finished_slices % 16 == 0 or finished_slices == len(byte_ranges):
                    elapsed = max(0.1, time.monotonic() - started_at)
                    mib_per_sec = (completed_bytes / (1024 * 1024)) / elapsed
                    print(
                        f'Drawing Studio LLM: Drive 并发拉取 {completed_bytes / (1024 ** 3):.2f}/'
                        f'{expected_size / (1024 ** 3):.2f} GiB ({mib_per_sec:.1f} MiB/s)',
                        flush=True,
                    )
    finally:
        os.close(fd)


def _download_drive_sequential(
    file_id: str,
    auth_headers: dict[str, str],
    part_path: Path,
    expected_size: int,
) -> None:
    import requests

    for attempt in range(4):
        offset = part_path.stat().st_size if part_path.exists() else 0
        req_headers = {**auth_headers}
        if offset > 0:
            req_headers['Range'] = f'bytes={offset}-'
        with requests.get(
            f'https://www.googleapis.com/drive/v3/files/{file_id}',
            params={'alt': 'media', 'supportsAllDrives': 'true'},
            headers=req_headers,
            stream=True,
            timeout=(30, 300),
        ) as resp:
            if resp.status_code not in (200, 206):
                if attempt < 3 and resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
            open_mode = 'ab' if resp.status_code == 206 else 'wb'
            with part_path.open(open_mode) as fp:
                for chunk in resp.iter_content(4 * 1024 * 1024):
                    if chunk:
                        fp.write(chunk)
        if not expected_size or part_path.stat().st_size == expected_size:
            break


def _download_from_drive(
    file_id: str,
    drive_token: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    workers: int | None = None,
    parallel_min_bytes: int = DRIVE_PARALLEL_MIN_BYTES,
    chunk_bytes: int = DRIVE_PARALLEL_CHUNK_BYTES,
) -> Path:
    import requests
    if not file_id or not drive_token:
        raise ValueError('缺少 Drive file_id 或 token')
    dest.parent.mkdir(parents=True, exist_ok=True)
    auth_headers = {'Authorization': f'Bearer {drive_token}'}
    meta_resp = requests.get(
        f'https://www.googleapis.com/drive/v3/files/{file_id}',
        params={'fields': 'id,name,size', 'supportsAllDrives': 'true'},
        headers=auth_headers,
        timeout=20,
    )
    meta_resp.raise_for_status()
    expected_size = int(meta_resp.json().get('size') or 0)

    if dest.is_file() and (not expected_size or dest.stat().st_size == expected_size):
        if not expected_sha256 or _sha256_file(dest).lower() == expected_sha256.lower():
            return dest

    part_path = dest.with_name(dest.name + '.part')
    worker_count = _resolve_drive_workers() if workers is None else max(1, min(DRIVE_PARALLEL_MAX_WORKERS, int(workers)))
    if expected_size >= parallel_min_bytes and worker_count > 1:
        try:
            _download_drive_parallel_range(
                file_id,
                auth_headers,
                part_path,
                expected_size,
                workers=worker_count,
                chunk_bytes=chunk_bytes,
            )
        except Exception as exc:
            print(f'Drawing Studio LLM: Drive 并发 Range 拉取回退单流模式 ({exc})', flush=True)
            part_path.unlink(missing_ok=True)
            _download_drive_sequential(file_id, auth_headers, part_path, expected_size)
    else:
        _download_drive_sequential(file_id, auth_headers, part_path, expected_size)

    if expected_size and part_path.stat().st_size != expected_size:
        raise RuntimeError(f'Drive 拉取大小不符（{part_path.stat().st_size} != {expected_size}）')
    if expected_sha256:
        actual = _sha256_file(part_path)
        if actual.lower() != expected_sha256.lower():
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f'Drive 模型 SHA-256 校验失败: {actual[:16]} != {expected_sha256[:16]}')
    part_path.replace(dest)
    return dest


def _extract_safe_tree(archive: Path, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = dest_dir.resolve()
    with tarfile.open(archive, 'r:gz') as tf:
        for member in tf.getmembers():
            rel = member.name.lstrip('./')
            if not rel or rel in {'.', '..'} or rel.startswith('/') or '..' in Path(rel).parts:
                continue
            target = (root_resolved / rel).resolve()
            if not str(target).startswith(str(root_resolved) + os.sep) and target != root_resolved:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym():
                link_target = member.linkname
                if link_target.startswith('/') or '..' in Path(link_target).parts:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(link_target)
                continue
            if not member.isfile():
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            with src, target.open('wb') as out:
                shutil.copyfileobj(src, out)
            if member.mode & 0o111 or target.name in {'ninfer-serve', 'llama-server', 'frpc'} or '.so' in target.name:
                target.chmod(0o755)


def _extract_flat(archive: Path, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tf:
        for member in tf.getmembers():
            if not (member.isfile() or member.issym()):
                continue
            name = Path(member.name).name
            if not name or name in {'.', '..'}:
                continue
            target = dest_dir / name
            if member.issym():
                if target.exists() or target.is_symlink():
                    target.unlink()
                link_target = Path(member.linkname).name if not member.linkname.startswith('/') else member.linkname
                target.symlink_to(link_target)
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            if target.exists() or target.is_symlink():
                target.unlink()
            with src, target.open('wb') as out:
                shutil.copyfileobj(src, out)
            if member.mode & 0o111 or name == 'llama-server' or '.so' in name:
                target.chmod(0o755)


def _select_release_assets() -> tuple[str, str, str | None]:
    import requests
    try:
        r = requests.get('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10', timeout=20)
        if r.status_code == 200:
            for rel in r.json():
                tag = str(rel.get('tag_name') or '')
                if not tag.startswith('b'):
                    continue
                assets = {a.get('name', ''): a.get('browser_download_url', '') for a in (rel.get('assets') or [])}
                main_name = f'llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz'
                cudart_name = f'cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz'
                if assets.get(main_name):
                    return tag, assets[main_name], assets.get(cudart_name)
    except Exception as exc:
        print(f'Drawing Studio LLM: GitHub 最新版本查询失败，使用保底版本 {PINNED_LLAMA_TAG} ({exc})', flush=True)
    return (
        PINNED_LLAMA_TAG,
        f'https://github.com/ggml-org/llama.cpp/releases/download/{PINNED_LLAMA_TAG}/llama-{PINNED_LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
        f'https://github.com/ggml-org/llama.cpp/releases/download/{PINNED_LLAMA_TAG}/cudart-llama-{PINNED_LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
    )


def _needs_cudart(binary: Path) -> bool:
    targets = [binary]
    seen = {str(binary)}
    for candidate in sorted(binary.parent.glob('libggml-cuda*.so*')):
        key = str(candidate)
        if key not in seen and candidate.exists():
            seen.add(key)
            targets.append(candidate)
    if str(binary.parent / 'libggml-cuda.so') not in seen and (binary.parent / 'libggml-cuda.so').exists():
        targets.append(binary.parent / 'libggml-cuda.so')

    env = _runtime_env()
    for target in targets:
        try:
            res = subprocess.run(['ldd', str(target)], env=env, capture_output=True, text=True, timeout=15)
            out = (res.stdout or '') + '\n' + (res.stderr or '')
            if 'not found' in out:
                return True
        except Exception:
            continue
    return False


def _build_from_source(binary: Path):
    src_dir = LLM_ROOT / 'llama.cpp'
    if not (src_dir / '.git').exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp.git', str(src_dir)], check=True)
    else:
        subprocess.run(['git', 'fetch', '--depth', '1', 'origin', 'master'], cwd=src_dir, check=True)
        subprocess.run(['git', 'checkout', '--detach', 'FETCH_HEAD'], cwd=src_dir, check=True)
    build_dir = src_dir / 'build'
    subprocess.run([
        'cmake', '-B', str(build_dir),
        '-DGGML_CUDA=ON',
        '-DCMAKE_CUDA_ARCHITECTURES=75;80;89;90',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_SERVER=ON',
    ], cwd=src_dir, check=True)
    jobs = str(max(1, os.cpu_count() or 2))
    subprocess.run(['cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', jobs], cwd=src_dir, check=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    built_bin = next((p for p in build_dir.rglob('llama-server') if p.is_file()), None)
    if not built_bin:
        raise RuntimeError('源码编译后未找到 llama-server 二进制')
    shutil.copy2(built_bin, binary)
    binary.chmod(0o755)
    for so in build_dir.rglob('*.so*'):
        if so.is_file() or so.is_symlink():
            dst = BIN_DIR / so.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if so.is_symlink():
                dst.symlink_to(os.readlink(so))
            else:
                shutil.copy2(so, dst)


def ensure_llama_server() -> Path:
    print('LLM_STAGE:binary', flush=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    binary = BIN_DIR / 'llama-server'
    if _binary_ok(binary):
        print('Drawing Studio LLM: 复用已安装的 llama-server', flush=True)
        return binary

    tag, main_url, cudart_url = _select_release_assets()
    tmp_dir = LLM_ROOT / 'tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    main_tgz = tmp_dir / f'llama-{tag}.tar.gz'
    try:
        if binary.is_file() and (BIN_DIR / 'libggml-cuda.so').is_file() and _needs_cudart(binary) and cudart_url:
            print(f'Drawing Studio LLM: 检测到 libggml-cuda 缺失 CUDA 运行库，补齐 {tag} cudart...', flush=True)
            cudart_tgz = tmp_dir / f'cudart-{tag}.tar.gz'
            _download_file(cudart_url, cudart_tgz)
            _extract_flat(cudart_tgz, BIN_DIR)
            cudart_tgz.unlink(missing_ok=True)
            if _binary_ok(binary):
                print('Drawing Studio LLM: 已补齐 CUDA 12.8 运行库，llama-server GPU 后端就绪', flush=True)
                return binary

        print(f'Drawing Studio LLM: 下载 llama.cpp {tag} CUDA 12.8 预编译包...', flush=True)
        _download_file(main_url, main_tgz)
        _extract_flat(main_tgz, BIN_DIR)
        if _needs_cudart(binary) and cudart_url:
            print('Drawing Studio LLM: 检测到缺失 CUDA 运行库，补齐 cudart...', flush=True)
            cudart_tgz = tmp_dir / f'cudart-{tag}.tar.gz'
            _download_file(cudart_url, cudart_tgz)
            _extract_flat(cudart_tgz, BIN_DIR)
            cudart_tgz.unlink(missing_ok=True)
        main_tgz.unlink(missing_ok=True)
        if _binary_ok(binary):
            print(f'Drawing Studio LLM: llama-server ({tag}) 就绪', flush=True)
            return binary
    except Exception as exc:
        print(f'Drawing Studio LLM: 预编译包准备失败，切换源码编译（{exc}）', flush=True)

    _build_from_source(binary)
    if not _binary_ok(binary):
        raise RuntimeError('llama-server 安装及 CUDA GPU 自检失败')
    return binary


def _ninfer_ok(binary: Path | None) -> bool:
    if not binary or not binary.is_file():
        return False
    try:
        res = subprocess.run([str(binary), '--help'], capture_output=True, text=True, timeout=15)
        return res.returncode == 0
    except Exception:
        return False


def ensure_ninfer_server(profile: str = 'l4_sm89') -> Path:
    print('LLM_STAGE:binary', flush=True)
    prof = str(profile or 'l4_sm89').strip().lower()
    if prof == 'g4_sm120a':
        src_dir = LLM_ROOT / 'ninfer-src'
        target_bin = src_dir / 'build' / 'rtx5090-release' / 'apps' / 'ninfer-serve'
        if _ninfer_ok(target_bin):
            print('Drawing Studio LLM: 复用已编译的 Blackwell NInfer (sm_120a)', flush=True)
            return target_bin
        print('Drawing Studio LLM: 安装依赖并源码编译 NInfer rtx5090-release (sm_120a)...', flush=True)
        subprocess.run(['apt-get', 'update', '-qq'], check=False)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'liburing-dev', 'ninja-build', 'cmake'], check=False)
        if not (src_dir / '.git').exists():
            subprocess.run(['git', 'clone', '--depth', '1', NINFER_G4_REPO, str(src_dir)], check=True)
        else:
            subprocess.run(['git', 'fetch', '--depth', '1', 'origin', 'main'], cwd=src_dir, check=True)
            subprocess.run(['git', 'checkout', '--detach', 'FETCH_HEAD'], cwd=src_dir, check=True)
        subprocess.run(['cmake', '--preset', 'rtx5090-release'], cwd=src_dir, check=True)
        jobs = str(max(2, os.cpu_count() or 4))
        subprocess.run(['cmake', '--build', '--preset', 'rtx5090-release', '--target', 'ninfer-serve', '-j', jobs], cwd=src_dir, check=True)
        if not _ninfer_ok(target_bin):
            raise RuntimeError('Blackwell NInfer 编译或自检失败')
        return target_bin

    # Default L4 Ada (sm_89) prebuilt package
    ninfer_dir = LLM_ROOT / 'ninfer-sm89'
    existing = next((p for p in ninfer_dir.rglob('ninfer-serve') if p.is_file()), None) if ninfer_dir.exists() else None
    if _ninfer_ok(existing):
        print(f'Drawing Studio LLM: 复用预编译 NInfer ({NINFER_SM89_TAG})', flush=True)
        return existing

    tmp_dir = LLM_ROOT / 'tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    archive = tmp_dir / NINFER_SM89_ASSET
    print(f'Drawing Studio LLM: 下载预编译 NInfer {NINFER_SM89_TAG} (sm_89)...', flush=True)
    _download_file(NINFER_SM89_URL, archive)
    actual_sha = _sha256_file(archive)
    if actual_sha.lower() != NINFER_SM89_SHA256.lower():
        archive.unlink(missing_ok=True)
        raise RuntimeError(f'NInfer 引擎 SHA-256 校验失败：{actual_sha[:16]}')
    _extract_safe_tree(archive, ninfer_dir)
    archive.unlink(missing_ok=True)
    binary = next((p for p in ninfer_dir.rglob('ninfer-serve') if p.is_file()), None)
    if not _ninfer_ok(binary):
        raise RuntimeError('ninfer-serve 解压或自检失败')
    print('Drawing Studio LLM: NInfer sm_89 引擎就绪', flush=True)
    return binary


def ensure_model_bundle(
    repo_id: str,
    filename: str,
    mmproj_filename: str | None = None,
    aux_filename: str | None = None,
    *,
    revision: str | None = None,
    hf_token: str | None = None,
    hf_endpoint: str | None = None,
    drive_file_id: str | None = None,
    mmproj_drive_file_id: str | None = None,
    aux_drive_file_id: str | None = None,
    drive_token: str | None = None,
    expected_sha256: str | None = None,
    aux_sha256: str | None = None,
) -> tuple[Path, Path | None, Path | None]:
    print('LLM_STAGE:model', flush=True)
    repo = validate_hf_repo_id(repo_id)
    rel_model = validate_safe_relpath(filename)
    rel_mmproj = validate_safe_relpath(mmproj_filename) if (mmproj_filename and str(mmproj_filename).strip()) else None
    rel_aux = validate_safe_relpath(aux_filename) if (aux_filename and str(aux_filename).strip()) else None
    rev = str(revision).strip() if (revision and str(revision).strip()) else None

    if hf_endpoint and str(hf_endpoint).strip():
        os.environ['HF_ENDPOINT'] = str(hf_endpoint).strip().rstrip('/')

    slug = repo.replace('/', '__')
    local_dir = MODELS_DIR / slug
    local_dir.mkdir(parents=True, exist_ok=True)
    token = str(hf_token).strip() if hf_token else None

    def _pull_one(rel: str, d_fid: str | None, sha: str | None, label: str) -> Path:
        dest = local_dir / Path(rel).name if '/' not in rel else local_dir / rel
        if d_fid and drive_token:
            try:
                print(f'Drawing Studio LLM: 优先从 Google Drive 缓存拉取{label} {Path(rel).name} ...', flush=True)
                return _download_from_drive(d_fid, drive_token, dest, expected_sha256=sha)
            except Exception as exc:
                print(f'Drawing Studio LLM: Drive 拉取失败，回退 Hugging Face ({exc})', flush=True)

        try:
            import huggingface_hub  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)
        try:
            import hf_transfer  # noqa: F401
            os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hf_transfer'], check=False)
            try:
                import hf_transfer  # noqa: F401
                os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
            except ImportError:
                pass
        from huggingface_hub import hf_hub_download

        print(f'Drawing Studio LLM: 从 Hugging Face 拉取{label} {repo}/{rel} ...', flush=True)
        dl_kwargs = {'repo_id': repo, 'filename': rel, 'local_dir': str(local_dir), 'token': token}
        if rev:
            dl_kwargs['revision'] = rev
        if hf_endpoint and str(hf_endpoint).strip():
            dl_kwargs['endpoint'] = str(hf_endpoint).strip().rstrip('/')
        out_path = Path(hf_hub_download(**dl_kwargs))
        if sha:
            actual = _sha256_file(out_path)
            if actual.lower() != sha.lower():
                raise RuntimeError(f'{label} SHA-256 校验失败: {actual[:16]} != {sha[:16]}')
        return out_path

    model_path = _pull_one(rel_model, drive_file_id, expected_sha256, '主模型')
    mmproj_path = _pull_one(rel_mmproj, mmproj_drive_file_id, None, '视觉投影权重') if rel_mmproj else None
    aux_path = _pull_one(rel_aux, aux_drive_file_id, aux_sha256, '附属词表') if rel_aux else None
    return model_path, mmproj_path, aux_path


def ensure_model(repo_id: str, filename: str, mmproj_filename: str | None = None, hf_token: str | None = None, **kwargs) -> tuple[Path, Path | None]:
    model_path, mmproj_path, _ = ensure_model_bundle(
        repo_id,
        filename,
        mmproj_filename=mmproj_filename,
        hf_token=hf_token,
        **kwargs,
    )
    return model_path, mmproj_path


def ensure_frpc_tunnel(cfg: dict) -> int | None:
    if not cfg.get('frp_enabled'):
        return None
    addr = str(cfg.get('frp_server_addr') or '').strip()
    token = str(cfg.get('frp_token') or '').strip()
    remote_port = int(cfg.get('frp_remote_port') or 7029)
    server_port = int(cfg.get('frp_server_port') or 7000)
    if not addr or not token:
        return None

    frpc_bin = LLM_ROOT / 'frpc'
    if not frpc_bin.is_file():
        tmp_dir = LLM_ROOT / 'tmp'
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tgz = tmp_dir / f'frp_{FRPC_VERSION}.tar.gz'
        print(f'Drawing Studio LLM: 下载 frpc v{FRPC_VERSION} 直连隧道客户端...', flush=True)
        _download_file(FRPC_URL, tgz)
        extract_dir = tmp_dir / f'frp_{FRPC_VERSION}'
        _extract_safe_tree(tgz, extract_dir)
        found = next((p for p in extract_dir.rglob('frpc') if p.is_file()), None)
        if not found:
            raise RuntimeError('frpc 压缩包内未找到可执行文件')
        shutil.copy2(found, frpc_bin)
        frpc_bin.chmod(0o755)
        tgz.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)

    toml_path = LLM_ROOT / 'frpc-llm.toml'
    toml_body = (
        f'serverAddr = {json.dumps(addr)}\n'
        f'serverPort = {server_port}\n'
        'auth.method = "token"\n'
        f'auth.token = {json.dumps(token)}\n\n'
        '[[proxies]]\n'
        'name = "ds-llm"\n'
        'type = "tcp"\n'
        'localIP = "127.0.0.1"\n'
        f'localPort = {LLM_PORT}\n'
        f'remotePort = {remote_port}\n'
    )
    toml_path.write_text(toml_body, encoding='utf-8')
    toml_path.chmod(0o600)

    log_fp = open(FRPC_LOG_FILE, 'wb', buffering=0)
    proc = subprocess.Popen(
        [str(frpc_bin), '-c', str(toml_path)],
        cwd=str(LLM_ROOT),
        stdout=log_fp,
        stderr=log_fp,
        start_new_session=True,
    )
    log_fp.close()
    return proc.pid


WIREPROXY_SUPERVISOR_SOURCE = '''#!/usr/bin/env python3
"""Userspace WireGuard outbound tunnel supervisor with 45s DDNS endpoint refresh."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

WORK_DIR = Path("/content/DrawingStudioLLM/wireproxy")
SPEC_FILE = WORK_DIR / "wg_spec.json"
WG_CONF = WORK_DIR / "wg.conf"
WP_CONF = WORK_DIR / "wireproxy.conf"
WP_BIN = WORK_DIR / "wireproxy"
WP_LOG = WORK_DIR / "wireproxy.log"
STATE_FILE = WORK_DIR / "state.json"

CHILD: subprocess.Popen | None = None
STOPPING = False


def _write_state(endpoint_ip: str, child_pid: int | None) -> None:
    try:
        STATE_FILE.write_text(
            json.dumps(
                {
                    "supervisor_pid": os.getpid(),
                    "wireproxy_pid": child_pid,
                    "endpoint_ip": endpoint_ip,
                    "updated_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        os.chmod(STATE_FILE, 0o600)
    except OSError:
        pass


def _stop_child() -> None:
    global CHILD
    proc = CHILD
    CHILD = None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _handle_sig(signum, frame) -> None:
    global STOPPING
    STOPPING = True
    _stop_child()
    sys.exit(0)


def _resolve_ipv4(host: str, fallback_ip: str) -> str:
    try:
        infos = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_DGRAM)
        if infos:
            return str(infos[0][4][0])
    except OSError:
        pass
    return fallback_ip


def _render_configs(spec: dict, endpoint_ip: str, endpoint_port: str) -> None:
    lines = [
        "[Interface]",
        f"PrivateKey = {spec['private_key']}",
        f"Address = {spec['address']}",
        "DNS = 1.1.1.1",
        "MTU = 1380",
        "",
        "[Peer]",
        f"PublicKey = {spec['server_pubkey']}",
    ]
    if spec.get("preshared_key"):
        lines.append(f"PresharedKey = {spec['preshared_key']}")
    lines.extend(
        [
            f"Endpoint = {endpoint_ip}:{endpoint_port}",
            "AllowedIPs = 10.0.0.0/24",
            "PersistentKeepalive = 20",
            "",
        ]
    )
    WG_CONF.write_text("\\n".join(lines), encoding="utf-8")
    os.chmod(WG_CONF, 0o600)

    wp_lines = [f"WGConfig = {WG_CONF}", ""]
    for listen_port in spec.get("ports") or [8090, 18080, 8782]:
        port_int = int(listen_port)
        wp_lines.extend(
            [
                "[TCPServerTunnel]",
                f"ListenPort = {port_int}",
                f"Target = 127.0.0.1:{port_int}",
                "",
            ]
        )
    WP_CONF.write_text("\\n".join(wp_lines), encoding="utf-8")
    os.chmod(WP_CONF, 0o600)


def main() -> None:
    global CHILD
    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    spec = json.loads(SPEC_FILE.read_text(encoding="utf-8"))
    raw_endpoint = str(spec["endpoint"]).strip()
    host, port = raw_endpoint.rsplit(":", 1)
    active_ip = _resolve_ipv4(host, host)

    while not STOPPING:
        next_ip = _resolve_ipv4(host, active_ip)
        if CHILD is None or CHILD.poll() is not None or (next_ip and next_ip != active_ip):
            if next_ip:
                active_ip = next_ip
            _stop_child()
            _render_configs(spec, active_ip, port)
            log_fp = open(WP_LOG, "ab", buffering=0)
            CHILD = subprocess.Popen(
                [str(WP_BIN), "-c", str(WP_CONF)],
                cwd=str(WORK_DIR),
                stdout=log_fp,
                stderr=log_fp,
            )
            log_fp.close()
            _write_state(active_ip, CHILD.pid)
        time.sleep(45.0)


if __name__ == "__main__":
    main()
'''


def ensure_wireproxy_tunnel(cfg: dict | None = None) -> int | None:
    conf = cfg if isinstance(cfg, dict) else {}
    priv_key = str(conf.get('wg_private_key') or '').strip()
    server_pub = str(conf.get('wg_server_pubkey') or '').strip()
    endpoint = str(conf.get('wg_endpoint') or '').strip()
    address = str(conf.get('wg_address') or '10.0.0.41/32').strip()
    preshared = str(conf.get('wg_preshared_key') or '').strip()
    if not (priv_key and server_pub and endpoint and ':' in endpoint):
        return None
    try:
        WIREPROXY_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(WIREPROXY_DIR, 0o700)
        wp_bin = WIREPROXY_DIR / 'wireproxy'
        if not wp_bin.is_file():
            tmp_dir = LLM_ROOT / 'tmp'
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tgz = tmp_dir / f'wireproxy_{WIREPROXY_VERSION}.tar.gz'
            print(f'Drawing Studio WG: 下载 wireproxy v{WIREPROXY_VERSION} 用户态直连隧道...', flush=True)
            _download_file(WIREPROXY_URL, tgz)
            extract_dir = tmp_dir / f'wireproxy_{WIREPROXY_VERSION}'
            _extract_safe_tree(tgz, extract_dir)
            found = next((p for p in extract_dir.rglob('wireproxy') if p.is_file()), None)
            if not found:
                raise RuntimeError('wireproxy 压缩包内未找到可执行文件')
            shutil.copy2(found, wp_bin)
            wp_bin.chmod(0o755)
            tgz.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)

        _stop_wireproxy()
        spec_path = WIREPROXY_DIR / 'wg_spec.json'
        spec_path.write_text(
            json.dumps(
                {
                    'address': address,
                    'endpoint': endpoint,
                    'server_pubkey': server_pub,
                    'private_key': priv_key,
                    'preshared_key': preshared,
                    'ports': list(WIREPROXY_PORTS),
                }
            ),
            encoding='utf-8',
        )
        spec_path.chmod(0o600)

        sup_script = WIREPROXY_DIR / 'supervisor.py'
        sup_script.write_text(WIREPROXY_SUPERVISOR_SOURCE, encoding='utf-8')
        sup_script.chmod(0o700)

        sup_log = open(WIREPROXY_DIR / 'supervisor.log', 'ab', buffering=0)
        proc = subprocess.Popen(
            [sys.executable, str(sup_script)],
            cwd=str(WIREPROXY_DIR),
            stdout=sup_log,
            stderr=sup_log,
            start_new_session=True,
        )
        sup_log.close()
        (WIREPROXY_DIR / 'supervisor.pid').write_text(str(proc.pid), encoding='utf-8')
        print(f'Drawing Studio WG: 已拉起 WireGuard 直连守护 ({address} -> {endpoint}, pid={proc.pid})', flush=True)
        return proc.pid
    except Exception as exc:
        print(f'Drawing Studio WG: 直连隧道启动跳过 ({exc})', flush=True)
        return None


def _server_health(timeout: float = 2.0) -> tuple[int, dict | None]:
    import requests
    try:
        r = requests.get(f'http://127.0.0.1:{LLM_PORT}/health', timeout=timeout)
        body = None
        try:
            body = r.json()
        except Exception:
            pass
        return r.status_code, body
    except Exception:
        return 0, None


def _start(argv: list[str], *, alias: str, model_path: Path, engine: str = 'llama_cpp', frpc_pid: int | None = None, wait_timeout: float = 360.0):
    import requests
    LLM_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = NINFER_LOG_FILE if engine == 'ninfer' else LOG_FILE
    print('LLM_STAGE:starting', flush=True)
    log_fp = open(log_path, 'wb', buffering=0)
    proc = subprocess.Popen(argv, cwd=str(LLM_ROOT), env=_runtime_env(), stdout=log_fp, stderr=log_fp, start_new_session=True)
    log_fp.close()

    STATE_FILE.write_text(json.dumps({
        'pid': proc.pid,
        'frpc_pid': frpc_pid,
        'engine': engine,
        'log_file': str(log_path),
        'port': LLM_PORT,
        'alias': alias,
        'model_path': str(model_path),
        'started_at': time.time(),
    }))
    STATE_FILE.chmod(0o600)

    deadline = time.monotonic() + float(wait_timeout)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors='replace')[-12000:] if log_path.is_file() else ''
            print(tail, flush=True)
            raise RuntimeError(f'{engine} 进程提前退出（exit={proc.returncode}）')
        code, _ = _server_health(timeout=3.0)
        if code == 200:
            gpu_name = subprocess.getoutput('nvidia-smi --query-gpu=name --format=csv,noheader').strip()
            mem = subprocess.getoutput('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits').strip()
            models_list = []
            try:
                mr = requests.get(f'http://127.0.0.1:{LLM_PORT}/v1/models', timeout=5)
                if mr.status_code == 200:
                    models_list = [m.get('id') for m in (mr.json().get('data') or []) if m.get('id')]
            except Exception:
                pass
            info = {
                'ok': True,
                'engine': engine,
                'port': LLM_PORT,
                'pid': proc.pid,
                'gpu': gpu_name,
                'memory': mem,
                'model_alias': alias,
                'models': models_list,
            }
            print('LLM_READY:' + json.dumps(info, ensure_ascii=False), flush=True)
            return info
        time.sleep(1.5)

    tail = log_path.read_text(errors='replace')[-12000:] if log_path.is_file() else ''
    print(tail, flush=True)
    raise RuntimeError(f'{engine} 启动超时（{int(wait_timeout)}s）；日志 {log_path}')


ASR_SERVER_SOURCE = '''#!/usr/bin/env python3
"""Loopback-only Qwen3-ASR-0.6B HTTP daemon on 127.0.0.1:8782 for Drawing Studio / Raft Voice."""
from __future__ import annotations

import base64
import inspect
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ASR_PKGS = "/content/DrawingStudioLLM/asr_pkgs"
if ASR_PKGS not in sys.path:
    sys.path.insert(0, ASR_PKGS)

ASR_ROOT = Path("/content/DrawingStudioLLM")
ASR_STATE_FILE = ASR_ROOT / "asr_process.json"
ASR_HOST = "127.0.0.1"
ASR_PORT = int(os.environ.get("ASR_PORT") or "8782")
ASR_MODEL_ID = os.environ.get("ASR_MODEL_ID") or "Qwen/Qwen3-ASR-0.6B"
MIN_CUDA_FREE_MIB = int(os.environ.get("ASR_MIN_CUDA_FREE_MIB") or "2200")

STARTED_AT = time.time()
INFER_LOCK = threading.Lock()
MODEL = None
ACTIVE_DEVICE = "pending"
SUPPORTS_CONTEXT = False
READY = False
LOAD_ERROR: str | None = None
LOAD_SECONDS: float | None = None
REQ_COUNT = 0


def _write_state(status: str) -> None:
    try:
        ASR_ROOT.mkdir(parents=True, exist_ok=True)
        ASR_STATE_FILE.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "port": ASR_PORT,
                    "model": ASR_MODEL_ID,
                    "device": ACTIVE_DEVICE,
                    "status": status,
                    "started_at": STARTED_AT,
                    "load_seconds": LOAD_SECONDS,
                    "error": LOAD_ERROR,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


def _select_device() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_mib = free_bytes // (1024 * 1024)
        if free_mib >= MIN_CUDA_FREE_MIB:
            return "cuda:0"
        print(
            f"[asr_server] Free GPU VRAM {free_mib} MiB < {MIN_CUDA_FREE_MIB} MiB; falling back to CPU RAM",
            flush=True,
        )
    except Exception:
        pass
    return "cpu"


def _load_worker() -> None:
    global MODEL, ACTIVE_DEVICE, SUPPORTS_CONTEXT, READY, LOAD_ERROR, LOAD_SECONDS
    try:
        import numpy as np
        import torch
        from qwen_asr import Qwen3ASRModel

        t0 = time.monotonic()
        target_device = _select_device()
        ACTIVE_DEVICE = target_device
        if target_device == "cpu":
            torch.set_num_threads(max(4, (os.cpu_count() or 8) - 2))
        print(f"[asr_server] Loading {ASR_MODEL_ID} on {target_device} (bfloat16)...", flush=True)
        loaded = Qwen3ASRModel.from_pretrained(
            ASR_MODEL_ID,
            dtype=torch.bfloat16,
            device_map=target_device,
            max_inference_batch_size=4,
            max_new_tokens=256,
        )
        sig_params = inspect.signature(loaded.transcribe).parameters
        SUPPORTS_CONTEXT = "context" in sig_params
        with INFER_LOCK, torch.inference_mode():
            _ = loaded.transcribe(audio=(np.zeros(8000, dtype=np.float32), 16000), language=None)
        if target_device.startswith("cuda"):
            torch.cuda.empty_cache()
        MODEL = loaded
        LOAD_SECONDS = round(time.monotonic() - t0, 2)
        READY = True
        _write_state("ready")
        vram = subprocess.getoutput("nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader").strip()
        print(
            f"[asr_server] Ready on {target_device} in {LOAD_SECONDS}s "
            f"(supports_context={SUPPORTS_CONTEXT}, vram={vram})",
            flush=True,
        )
    except BaseException as exc:
        LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        _write_state("error")
        print(f"[asr_server] Failed to load model: {LOAD_ERROR}", file=sys.stderr, flush=True)


class AsrHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 75

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        want_close = code >= 400 or self.headers.get("Connection", "").strip().lower() == "close"
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close" if want_close else "keep-alive")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] in ("/health", "/"):
            code = 200 if READY else 503
            self._send_json(
                code,
                {
                    "ok": READY,
                    "status": "ready" if READY else ("error" if LOAD_ERROR else "loading"),
                    "model": ASR_MODEL_ID,
                    "device": ACTIVE_DEVICE,
                    "pid": os.getpid(),
                    "port": ASR_PORT,
                    "load_seconds": LOAD_SECONDS,
                    "uptime_s": round(time.time() - STARTED_AT, 1),
                    "requests": REQ_COUNT,
                    "supports_context": SUPPORTS_CONTEXT,
                    "error": LOAD_ERROR,
                },
            )
            return
        self._send_json(404, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:
        global REQ_COUNT
        path = self.path.split("?", 1)[0]
        if path != "/transcribe":
            self._send_json(404, {"ok": False, "error": "not_found"})
            return
        if not READY or MODEL is None:
            self._send_json(
                503,
                {
                    "ok": False,
                    "error": LOAD_ERROR or "asr_model_loading",
                    "status": "error" if LOAD_ERROR else "loading",
                },
            )
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"invalid_json: {exc}"})
            return

        pcm_b64 = payload.get("pcm_b64") or ""
        opus_b64 = payload.get("opus_b64") or ""
        try:
            sample_rate = int(payload.get("sample_rate") or 16000)
        except (TypeError, ValueError):
            sample_rate = 16000
        sample_rate = max(8000, min(48000, sample_rate))
        language = payload.get("language")
        language = language.strip() or None if isinstance(language, str) else None
        context_hint = payload.get("context")
        context_hint = context_hint.strip() or None if isinstance(context_hint, str) else None

        try:
            if opus_b64:
                opus_bytes = base64.b64decode(opus_b64)
                dec = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-f", "ogg", "-i", "pipe:0",
                        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "pipe:1",
                    ],
                    input=opus_bytes,
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
                pcm_bytes = dec.stdout
            else:
                pcm_bytes = base64.b64decode(pcm_b64) if pcm_b64 else b""
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"invalid_audio_payload: {exc}"})
            return

        if len(pcm_bytes) % 2 == 1:
            pcm_bytes = pcm_bytes[:-1]
        if len(pcm_bytes) < 640:
            self._send_json(
                200,
                {"ok": True, "text": "", "language": "", "duration_s": 0.0, "infer_ms": 0},
            )
            return

        import numpy as np
        import torch

        pcm_i16 = np.frombuffer(pcm_bytes, dtype="<i2")
        waveform = pcm_i16.astype(np.float32) / 32768.0
        duration_s = round(len(waveform) / float(sample_rate), 3)

        t0 = time.monotonic()
        try:
            kwargs = {"audio": (waveform, sample_rate), "language": language}
            if SUPPORTS_CONTEXT and context_hint:
                kwargs["context"] = context_hint
            with INFER_LOCK, torch.inference_mode():
                outputs = MODEL.transcribe(**kwargs)
            infer_ms = round((time.monotonic() - t0) * 1000)
            REQ_COUNT += 1
            first = outputs[0] if outputs else None
            transcript = (getattr(first, "text", "") or "").strip()
            detected_lang = (getattr(first, "language", "") or "").strip()
            self._send_json(
                200,
                {
                    "ok": True,
                    "text": transcript,
                    "language": detected_lang,
                    "duration_s": duration_s,
                    "infer_ms": infer_ms,
                },
            )
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    _write_state("loading")
    server = ThreadingHTTPServer((ASR_HOST, ASR_PORT), AsrHandler)
    server.daemon_threads = True

    def _shutdown(signum, frame):
        _write_state("stopped")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    loader = threading.Thread(target=_load_worker, name="asr-loader", daemon=True)
    loader.start()
    print(f"[asr_server] Listening on http://{ASR_HOST}:{ASR_PORT} (pid={os.getpid()})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
'''


def ensure_asr_pkgs() -> Path:
    ASR_PKGS_DIR.mkdir(parents=True, exist_ok=True)
    required_dirs = ('qwen_asr', 'transformers', 'huggingface_hub', 'tokenizers', 'soynlp')
    if all((ASR_PKGS_DIR / d).is_dir() for d in required_dirs) and (ASR_PKGS_DIR / 'nagisa').is_dir():
        return ASR_PKGS_DIR

    print('Drawing Studio ASR: 准备隔离 Python 依赖目录 (qwen-asr 0.0.6)...', flush=True)
    subprocess.run(
        [
            sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', '--no-deps',
            '--target', str(ASR_PKGS_DIR),
            'qwen-asr==0.0.6',
            'qwen-omni-utils',
            'transformers==4.57.6',
            'huggingface-hub==0.36.0',
            'tokenizers',
            'soynlp',
        ],
        check=True,
    )
    nagisa_dir = ASR_PKGS_DIR / 'nagisa'
    if not nagisa_dir.is_dir():
        nagisa_dir.mkdir(parents=True, exist_ok=True)
        (nagisa_dir / '__init__.py').write_text('Tagging = object\n', encoding='utf-8')
    return ASR_PKGS_DIR


def ensure_asr_server(cfg: dict | None = None) -> dict | None:
    conf = cfg if isinstance(cfg, dict) else {}
    if conf.get('enable_asr') is False:
        return None
    try:
        ensure_asr_pkgs()
        _stop_asr()
        ASR_SERVER_SCRIPT.write_text(ASR_SERVER_SOURCE, encoding='utf-8')
        ASR_SERVER_SCRIPT.chmod(0o755)
        env = os.environ.copy()
        env['ASR_PORT'] = str(ASR_PORT)
        env['ASR_MODEL_ID'] = str(conf.get('asr_model_id') or ASR_DEFAULT_MODEL)
        if conf.get('hf_endpoint') and str(conf['hf_endpoint']).strip():
            env['HF_ENDPOINT'] = str(conf['hf_endpoint']).strip().rstrip('/')
        if conf.get('hf_token') and str(conf['hf_token']).strip():
            env['HF_TOKEN'] = str(conf['hf_token']).strip()
        log_fp = open(ASR_LOG_FILE, 'wb', buffering=0)
        proc = subprocess.Popen(
            [sys.executable, str(ASR_SERVER_SCRIPT)],
            cwd=str(LLM_ROOT),
            env=env,
            stdout=log_fp,
            stderr=log_fp,
            start_new_session=True,
        )
        log_fp.close()
        time.sleep(0.8)
        if proc.poll() is not None:
            tail = ASR_LOG_FILE.read_text(errors='replace')[-2000:] if ASR_LOG_FILE.is_file() else ''
            print(f'Drawing Studio ASR: 侧车启动失败 (exit={proc.returncode}): {tail}', flush=True)
            return None
        print(f'Drawing Studio ASR: 已在 127.0.0.1:{ASR_PORT} 后台拉起 {env["ASR_MODEL_ID"]} (pid={proc.pid})', flush=True)
        return {'pid': proc.pid, 'port': ASR_PORT, 'model': env['ASR_MODEL_ID']}
    except Exception as exc:
        print(f'Drawing Studio ASR: 侧车启动跳过 ({exc})', flush=True)
        return None


def bootstrap_llm(config: dict | None = None):
    cfg = config if isinstance(config, dict) else {}
    LLM_ROOT.mkdir(parents=True, exist_ok=True)
    engine = str(cfg.get('engine') or 'llama_cpp').strip().lower()
    if engine not in {'llama_cpp', 'ninfer'}:
        engine = 'llama_cpp'

    if engine == 'ninfer':
        profile = str(cfg.get('ninfer_profile') or 'l4_sm89').strip().lower()
        binary = ensure_ninfer_server(profile)
        model_path, _, aux_path = ensure_model_bundle(
            cfg.get('repo_id', ''),
            cfg.get('filename', ''),
            aux_filename=cfg.get('aux_filename'),
            revision=cfg.get('revision'),
            hf_token=cfg.get('hf_token'),
            hf_endpoint=cfg.get('hf_endpoint'),
            drive_file_id=cfg.get('drive_file_id'),
            aux_drive_file_id=cfg.get('aux_drive_file_id'),
            drive_token=cfg.get('drive_token'),
            expected_sha256=cfg.get('expected_sha256'),
            aux_sha256=cfg.get('aux_sha256'),
        )
        _stop()
        config_toml = write_ninfer_g4_toml(cfg, LLM_ROOT / 'ninfer-qwen4.toml') if profile == 'g4_sm120a' else None
        argv = build_ninfer_argv(binary, model_path, cfg, aux_path=aux_path, config_toml=config_toml)
        alias = str(cfg.get('model_alias') or 'qwen4-35b-a3b-uncensored').strip() or 'qwen4-35b-a3b-uncensored'
        frpc_pid = ensure_frpc_tunnel(cfg)
        ensure_wireproxy_tunnel(cfg)
        started_llm = _start(argv, alias=alias, model_path=model_path, engine='ninfer', frpc_pid=frpc_pid, wait_timeout=480.0)
        ensure_asr_server(cfg)
        return started_llm

    binary = ensure_llama_server()
    mmproj = cfg.get('mmproj_filename') if cfg.get('enable_vision') else None
    model_path, mmproj_path, _ = ensure_model_bundle(
        cfg.get('repo_id', ''),
        cfg.get('filename', ''),
        mmproj_filename=mmproj,
        revision=cfg.get('revision'),
        hf_token=cfg.get('hf_token'),
        hf_endpoint=cfg.get('hf_endpoint'),
        drive_file_id=cfg.get('drive_file_id'),
        mmproj_drive_file_id=cfg.get('mmproj_drive_file_id'),
        drive_token=cfg.get('drive_token'),
        expected_sha256=cfg.get('expected_sha256'),
    )
    _stop()
    argv = build_server_argv(binary, model_path, cfg, mmproj_path=mmproj_path)
    alias = str(cfg.get('model_alias') or 'qwen3.8-27b-uncensored').strip() or 'qwen3.8-27b-uncensored'
    frpc_pid = ensure_frpc_tunnel(cfg)
    ensure_wireproxy_tunnel(cfg)
    started_llm = _start(argv, alias=alias, model_path=model_path, engine='llama_cpp', frpc_pid=frpc_pid, wait_timeout=360.0)
    ensure_asr_server(cfg)
    return started_llm


def restart_llm(config: dict | None = None):
    return bootstrap_llm(config)


def read_server_log(lines: int = 120) -> str:
    log_path = LOG_FILE
    if STATE_FILE.is_file():
        try:
            st = json.loads(STATE_FILE.read_text())
            if st.get('log_file'):
                cand = Path(st['log_file'])
                if cand.is_file():
                    log_path = cand
        except Exception:
            pass
    if not log_path.is_file():
        return ''
    text = log_path.read_text(errors='replace').splitlines()
    return '\n'.join(text[-max(1, min(1000, int(lines))):])
