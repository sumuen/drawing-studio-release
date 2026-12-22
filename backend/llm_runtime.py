"""Dedicated Colab LLM runtime manager (llama-server + OpenAI proxy pool)."""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import math
import os
import random
import re
import time
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode

import httpx
from websockets.asyncio.client import connect

from .runtime import (
    AdapterError,
    DEFAULT_COLAB_ACCOUNT_ID,
    GPU_VRAM_GB,
    HIGH_RAM_FIXED_GPUS,
    OAuth,
    ROOT,
    TUNNEL,
    TunnelRequestError,
    _classify_assign_payload,
    _classify_http_error,
    _strip_xssi,
    effective_gpu_vram_gb,
    normalize_colab_account_id,
    normalize_start_policy,
    private_json,
)

log = logging.getLogger(__name__)

_ACTIVE_LLM_STATES = {
    'allocating', 'waiting_for_capacity', 'bootstrapping',
    'downloading_binary', 'downloading_model', 'starting_llm',
    'ready', 'stopping', 'allocation_unknown',
}

MAX_PROXY_KERNELS = 4
PROXY_KERNEL_VERIFIED_TTL = 30.0
PAYLOAD_ZLIB_MIN_BYTES = 4096
REMOTE_PAYLOAD_THRESHOLD_BYTES = 1_500_000
REMOTE_PAYLOAD_CHUNK_BYTES = 750_000
STREAM_QUEUE_MAXSIZE = 128
SSE_KEEPALIVE_INTERVAL = 15.0
DIRECT_WG_CONNECT_TIMEOUT = 1.6
DIRECT_WG_COOLDOWN_SECONDS = 20.0
DIRECT_WG_ALLOWED_PORTS = frozenset({8090, 18080, 8782})
NINFER_PROFILE_REQUIRED_GPU = {
    'l4_sm89': 'L4',
    'g4_sm120a': 'G4',
}


def validate_ninfer_gpu_compatibility(cfg: dict, target_gpus: list[str], *, gpu_strategy: str = 'single') -> list[str]:
    """Verify selected GPU(s) match NInfer compiled architecture (sm_89=L4, sm_120a=G4)."""
    engine = str((cfg or {}).get('engine') or 'llama_cpp').strip().lower()
    if engine != 'ninfer':
        return list(target_gpus)
    profile = str((cfg or {}).get('ninfer_profile') or 'l4_sm89').strip().lower()
    required = NINFER_PROFILE_REQUIRED_GPU.get(profile)
    if not required:
        raise AdapterError(f'未知的 NInfer 架构配置：{profile}')
    normalized = [str(g or '').strip().upper() for g in (target_gpus or []) if g]
    matched = [g for g in normalized if g == required]
    if not matched:
        chosen = ', '.join(normalized) or str((cfg or {}).get('gpu') or '')
        raise AdapterError(
            f'NInfer ({profile}) 仅兼容 {required} 架构，当前目标 GPU（{chosen}）不匹配；'
            f'请改用 {required} 或切换为 llama.cpp 预设'
        )
    if gpu_strategy == 'single' and normalized[0] != required:
        raise AdapterError(
            f'NInfer ({profile}) 仅兼容 {required} 架构，无法在 {normalized[0]} 上运行；'
            f'请改用 {required} 或切换为 llama.cpp 预设'
        )
    return matched


def _ws_is_open(ws) -> bool:
    if ws is None:
        return False
    state = getattr(ws, 'state', None)
    if state is not None:
        name = getattr(state, 'name', None)
        if name is not None:
            return name == 'OPEN'
        return state == 1
    if getattr(ws, 'closed', None) is not None:
        return not bool(ws.closed)
    return getattr(ws, 'close_code', None) is None


def _slot_kid(slot) -> str:
    return slot['kid'] if isinstance(slot, dict) else str(slot)

LLM_PRESETS = [
    {
        'id': 'qwen4-35b-a3b-l4-ninfer',
        'group': 'qwen4-ninfer',
        'engine': 'ninfer',
        'ninfer_profile': 'l4_sm89',
        'label': 'Qwen4-35B-A3B 无审核 · L4 256K 性价比版（NInfer Heretic V2 IQ4_XS · ~147 tok/s）',
        'repo_id': 'SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3',
        'filename': 'Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer',
        'aux_filename': 'Qwen4-Engram-IQ4_NL.ninfer',
        'mmproj_filename': None,
        'model_alias': 'qwen4-35b-a3b-uncensored',
        'size_gb': 21.96,
        'aux_gb': 11.52,
        'mmproj_gb': 0.0,
        'vram_estimate_gb': 19.3,
        'ram_estimate_gb': 40.0,
        'recommended_gpu': 'L4',
        'default_ctx_size': 262144,
        'default_kv_cache_type': 'int8',
        'default_parallel': 2,
        'default_enable_thinking': True,
        'default_enable_vision': True,
        'expected_sha256': '93d0d106209dfe75c1b66d57847b02f89b969dfadfc3c12b2d531ff5a60b9f76',
        'aux_sha256': 'a1cdbf066b838fa3c9a83f2687ecac22bb14d3c242590c29616a804a15ee8aaf',
        'uncensored': True,
        'notes': 'dsh 线上 L4 验证方案（2.73 CU/h）：预编译 NInfer sm_89 + 宿主锁页专家 + RAM Engram + DFlash2 + Vision Overlay，实测 ~147 tok/s，2×256K',
    },
    {
        'id': 'qwen4-35b-a3b-unbound-l4-ninfer',
        'group': 'qwen4-ninfer',
        'engine': 'ninfer',
        'ninfer_profile': 'l4_sm89',
        'label': 'Qwen4-35B-A3B Unbound v1.4 · L4 256K 版（NInfer IQ4_XS + MTP1207 + DFlash2 + Vision · Drive 缓存）',
        'repo_id': 'nokeepai/Qwen4-35B-A3B-Unbound',
        'filename': 'Qwen4-35B-A3B-Unbound-v1.4-IQ4_XS-MTP1207-DFlash2-Q8_0-Vision.ninfer',
        'aux_filename': 'Qwen4-Engram-Q8_0.ninfer',
        'mmproj_filename': None,
        'model_alias': 'qwen4-35b-a3b-unbound',
        'size_gb': 22.10,
        'aux_gb': 21.76,
        'mmproj_gb': 0.0,
        'vram_estimate_gb': 20.8,
        'ram_estimate_gb': 45.0,
        'recommended_gpu': 'L4',
        'default_ctx_size': 262144,
        'default_kv_cache_type': 'int8',
        'default_parallel': 2,
        'default_enable_thinking': True,
        'default_enable_vision': True,
        'aux_sha256': '55c984e64099a15f8e6a1706a5b69dc450b34e255fa88b910ddb434e39b834dc',
        'uncensored': True,
        'notes': '基于 nokeepai/Qwen4-35B-A3B-Unbound v1.4 IQ4_XS GGUF 无损封装的 NInfer v3（含 1207 MTP、RadixArk DFlash2 Q8_0 与 Vision），搭配高精度 Qwen4-Engram-Q8_0.ninfer（20.27 GiB 常驻 52G RAM）；需预先上传至 Drive models/llm 目录以命中缓存。',
    },
    {
        'id': 'qwen4-35b-a3b-l4-ninfer-iq3s',
        'group': 'qwen4-ninfer',
        'engine': 'ninfer',
        'ninfer_profile': 'l4_sm89',
        'label': 'Qwen4-35B-A3B 无审核 · L4 256K 省内存版（NInfer Heretic V2 IQ3_S）',
        'repo_id': 'SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3',
        'filename': 'Qwen4-Heretic-V2-IQ3_S-Vision-MTP-DFlash2-Q8_0.ninfer',
        'aux_filename': 'Qwen4-Engram-IQ4_NL.ninfer',
        'mmproj_filename': None,
        'model_alias': 'qwen4-35b-a3b-uncensored',
        'size_gb': 19.73,
        'aux_gb': 11.52,
        'mmproj_gb': 0.0,
        'vram_estimate_gb': 17.5,
        'ram_estimate_gb': 38.0,
        'recommended_gpu': 'L4',
        'default_ctx_size': 262144,
        'default_kv_cache_type': 'int8',
        'default_parallel': 2,
        'default_enable_thinking': True,
        'default_enable_vision': True,
        'expected_sha256': '05409521acb48237adb7788d15f10ea6cbb562fc26fcf7cb36b13cd2ff5db4a7',
        'aux_sha256': 'a1cdbf066b838fa3c9a83f2687ecac22bb14d3c242590c29616a804a15ee8aaf',
        'uncensored': True,
        'notes': 'L4 内存极端紧张时兜底版（IQ3_S 19.73 GB）',
    },
    {
        'id': 'qwen4-35b-a3b-g4-ninfer',
        'group': 'qwen4-ninfer',
        'engine': 'ninfer',
        'ninfer_profile': 'g4_sm120a',
        'label': 'Qwen4-35B-A3B 无审核 · G4 96GB 满血 512K 版（NInfer AllowA4 NVFP4 · ~432 tok/s）',
        'repo_id': 'Gabt123/Qwen4-35B-A3B-Heretic-NVFP4-NInfer-V3',
        'revision': 'AllowA4',
        'filename': 'qwen4_35b_a3b_heretic_allowA4.ninfer',
        'aux_filename': '',
        'mmproj_filename': None,
        'model_alias': 'qwen4-35b-a3b-uncensored',
        'size_gb': 33.7,
        'mmproj_gb': 0.0,
        'vram_estimate_gb': 45.0,
        'ram_estimate_gb': 20.0,
        'recommended_gpu': 'G4',
        'default_ctx_size': 524288,
        'default_kv_cache_type': 'nvfp4',
        'default_parallel': 12,
        'default_enable_thinking': True,
        'default_enable_vision': True,
        'uncensored': True,
        'notes': 'dsh 96GB Blackwell G4 满血方案：源码原生 sm_120a + AllowA4 NVFP4 + PLE 全驻显存 + DFlash2(K=7) + KV nvfp4/fp8/fp32，单路 ~432 tok/s，12×512K',
    },
    {
        'id': 'essay-humanizer-v2-4b-grpo-q8',
        'group': 'essay-humanizer',
        'engine': 'llama_cpp',
        'label': 'Essay Humanizer v2.0 · 4B GRPO Q8_0（论文/工科摘要去 AI 味 · 52/52 人工 · 8G/T4 可跑）',
        'repo_id': 'HiggsQi/essay-humanizer',
        'filename': 'v2.0/qwen3.5-4b-base-gguf/Qwen3.5-4B-Base.Q8_0.gguf',
        'mmproj_filename': None,
        'model_alias': 'essay-humanizer-v2-4b',
        'size_gb': 4.61,
        'mmproj_gb': 0.0,
        'recommended_gpu': 'T4',
        'default_ctx_size': 16384,
        'default_kv_cache_type': 'q8_0',
        'default_parallel': 4,
        'default_enable_thinking': False,
        'default_enable_vision': False,
        'uncensored': False,
        'notes': 'HiggsQi 开源 v2.0 满贯版（52/52 人工判定，0/52 硬指标触发），仅 4.61 GB，免费 T4 16GB / L4 秒起，内置议论文与 GB/T 6447 工科摘要一键去 AI 味模式',
    },
    {
        'id': 'essay-humanizer-v2-9b-grpo-q4',
        'group': 'essay-humanizer',
        'engine': 'llama_cpp',
        'label': 'Essay Humanizer v2.0 · 9B GRPO Q4_K_M（深度论文去 AI 味 · T4/L4 可跑）',
        'repo_id': 'HiggsQi/essay-humanizer',
        'filename': 'v2.0/qwen3.5-9b-base-gguf/Qwen3.5-9B-Base.Q4_K_M.gguf',
        'mmproj_filename': None,
        'model_alias': 'essay-humanizer-v2-9b',
        'size_gb': 5.83,
        'mmproj_gb': 0.0,
        'recommended_gpu': 'T4',
        'default_ctx_size': 16384,
        'default_kv_cache_type': 'q8_0',
        'default_parallel': 4,
        'default_enable_thinking': False,
        'default_enable_vision': False,
        'uncensored': False,
        'notes': 'HiggsQi 开源 v2.0 9B GRPO 版本，5.83 GB，更强学术词汇多样性，T4 16GB / L4 均轻松运行',
    },
    {
        'id': 'huihui-qwen3.8-27b-ud-q4-k-xl',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · Huihui UD-Q4_K_XL（推荐 L4）',
        'repo_id': 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
        'filename': 'Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf',
        'mmproj_filename': 'mmproj-model-bf16.gguf',
        'model_alias': 'qwen3.8-27b-uncensored',
        'size_gb': 16.2,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'L4',
        'default_ctx_size': 32768,
        'uncensored': True,
        'notes': '高口碑通用去审核版，16.2 GB 适配 24 GB L4 留足 KV 缓存余量',
    },
    {
        'id': 'huihui-qwen3.8-27b-ud-dw-q4-k-m',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · Huihui UD-DW-Q4_K_M（省显存长上下文）',
        'repo_id': 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
        'filename': 'Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf',
        'mmproj_filename': 'mmproj-model-bf16.gguf',
        'model_alias': 'qwen3.8-27b-uncensored',
        'size_gb': 15.4,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'L4',
        'default_ctx_size': 49152,
        'uncensored': True,
        'notes': '15.4 GB 动态加权 4-bit，L4 上可开更大上下文窗口',
    },
    {
        'id': 'heretic-qwen3.8-27b-q4-k-m',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · Heretic Q4_K_M（低损伤正交去拒绝）',
        'repo_id': '0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF',
        'filename': 'Qwen3.8-27B-Heretic-Q4_K_M.gguf',
        'mmproj_filename': None,
        'model_alias': 'qwen3.8-27b-heretic',
        'size_gb': 15.4,
        'mmproj_gb': 0.0,
        'recommended_gpu': 'L4',
        'default_ctx_size': 32768,
        'uncensored': True,
        'notes': 'Heretic SVD 引导正交去拒绝，保留原生推理与编程能力',
    },
    {
        'id': 'hauhaucs-qwen3.8-27b-aggressive-q4-k-p',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · HauhauCS Aggressive Q4_K_P',
        'repo_id': 'HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF',
        'filename': 'Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf',
        'mmproj_filename': 'mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf',
        'model_alias': 'qwen3.8-27b-aggressive',
        'size_gb': 16.7,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'L4',
        'default_ctx_size': 32768,
        'uncensored': True,
        'notes': '激进去拒绝版本，几乎零拒答，支持视觉多模态',
    },
    {
        'id': 'huihui-qwen3.8-27b-ud-q5-k-xl',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · Huihui UD-Q5_K_XL（需 A100 / G4 / H100）',
        'repo_id': 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
        'filename': 'Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf',
        'mmproj_filename': 'mmproj-model-bf16.gguf',
        'model_alias': 'qwen3.8-27b-uncensored-q5',
        'size_gb': 19.3,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'A100',
        'default_ctx_size': 65536,
        'uncensored': True,
        'notes': '5-bit 高精度无审核版，24 GB L4 显存较紧，建议 40 GB+ 显卡',
    },
    {
        'id': 'huihui-qwen3.8-27b-q8-0',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 无审核 · Huihui Q8_0（需 A100 / G4 / H100）',
        'repo_id': 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
        'filename': 'Huihui-Qwen3.8-27B-abliterated-Q8_0.gguf',
        'mmproj_filename': 'mmproj-model-bf16.gguf',
        'model_alias': 'qwen3.8-27b-uncensored-q8',
        'size_gb': 27.1,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'A100',
        'default_ctx_size': 65536,
        'uncensored': True,
        'notes': '8-bit 近无损质量，权重即超 27 GB，需 40 GB+ 显卡',
    },
    {
        'id': 'unsloth-qwen3.8-27b-ud-q4-k-xl',
        'group': 'qwen3.8-gguf',
        'engine': 'llama_cpp',
        'label': 'Qwen3.8-27B 官方原版 · Unsloth UD-Q4_K_XL（对照用）',
        'repo_id': 'unsloth/Qwen3.8-27B-GGUF',
        'filename': 'Qwen3.8-27B-UD-Q4_K_XL.gguf',
        'mmproj_filename': 'mmproj-BF16.gguf',
        'model_alias': 'qwen3.8-27b',
        'size_gb': 16.5,
        'mmproj_gb': 0.87,
        'recommended_gpu': 'L4',
        'default_ctx_size': 32768,
        'uncensored': False,
        'notes': 'Unsloth Dynamic 2.0 原版量化对照',
    },
]

_PRESET_MAP = {p['id']: p for p in LLM_PRESETS}

DEFAULT_LLM_CONFIG = {
    'preset_id': 'huihui-qwen3.8-27b-ud-q4-k-xl',
    'engine': 'llama_cpp',
    'ninfer_profile': 'l4_sm89',
    'repo_id': 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF',
    'revision': '',
    'filename': 'Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf',
    'aux_filename': '',
    'mmproj_filename': 'mmproj-model-bf16.gguf',
    'model_alias': 'qwen3.8-27b-uncensored',
    'gpu': 'L4',
    'mode': 'temporary',
    'idle_minutes': 60,
    'ctx_size': 32768,
    'kv_cache_type': 'q8_0',
    'parallel': 2,
    'gpu_layers': 999,
    'enable_thinking': True,
    'enable_vision': False,
    'high_ram': False,
    'use_drive_cache': True,
    'hf_endpoint': '',
    'expert_cache_mib': 11500,
    'host_cache_mib': 4096,
    'kv_resident': 32768,
    'draft_tokens': 6,
    'frp_enabled': False,
    'frp_server_addr': '',
    'frp_server_port': 7000,
    'frp_remote_port': 7029,
    'frp_token': '',
    'hf_token': '',
    'account_id': '',
    'gpu_strategy': 'single',
    'fallback_gpus': ['L4', 'A100', 'H100', 'G4'],
    'min_vram_gb': 24,
    'auto_retry': False,
    'max_retries': 20,
    'retry_interval': 30,
}

HTTP_PROXY_CODE = '''
import base64 as _b64, json as _json, os as _os, requests as _requests, zlib as _zlib
_payload_path = globals().get('PAYLOAD_PATH')
if _payload_path:
    try:
        with open(_payload_path, 'rb') as _pf:
            _raw_spec = _pf.read()
    finally:
        try:
            _os.unlink(_payload_path)
        except OSError:
            pass
else:
    _raw_spec = _b64.b64decode(PAYLOAD)
if globals().get('PAYLOAD_ZLIB'):
    _raw_spec = _zlib.decompress(_raw_spec)
_d = _json.loads(_raw_spec)
_port = int(_d.get('port') or 18080)
_u = f'http://127.0.0.1:{_port}/' + _d['path'].lstrip('/')
_r = _requests.request(
    _d['method'],
    _u,
    params=_d.get('params'),
    json=_d.get('json'),
    data=_b64.b64decode(_d['data']) if _d.get('data') is not None else None,
    headers=_d.get('headers') or {},
    timeout=(20, _d['timeout']),
)
print('LLM_HTTP:' + _json.dumps({
    'status': _r.status_code,
    'headers': {k: v for k, v in _r.headers.items() if k.lower() in ('content-type', 'cache-control')},
    'body': _b64.b64encode(_r.content).decode('ascii'),
}), flush=True)
'''

STREAM_PROXY_CODE = '''
import base64 as _b64, json as _json, os as _os, requests as _requests, zlib as _zlib
_payload_path = globals().get('PAYLOAD_PATH')
if _payload_path:
    try:
        with open(_payload_path, 'rb') as _pf:
            _raw_spec = _pf.read()
    finally:
        try:
            _os.unlink(_payload_path)
        except OSError:
            pass
else:
    _raw_spec = _b64.b64decode(PAYLOAD)
if globals().get('PAYLOAD_ZLIB'):
    _raw_spec = _zlib.decompress(_raw_spec)
_d = _json.loads(_raw_spec)
_port = int(_d.get('port') or 18080)
_u = f'http://127.0.0.1:{_port}/' + _d['path'].lstrip('/')
with _requests.request(
    _d['method'],
    _u,
    json=_d.get('json'),
    headers=_d.get('headers') or {},
    stream=True,
    timeout=(20, _d['timeout']),
) as _r:
    print('LLM_HEAD:' + _json.dumps({
        'status': _r.status_code,
        'content_type': _r.headers.get('content-type', 'text/event-stream; charset=utf-8'),
    }), flush=True)
    for _chunk in _r.iter_content(chunk_size=None):
        if _chunk:
            print('LLM_DATA:' + _b64.b64encode(_chunk).decode('ascii'), flush=True)
print('LLM_END', flush=True)
'''


def _encode_proxy_payload(spec: dict) -> tuple[bytes, bool]:
    raw = json.dumps(spec).encode('utf-8')
    if len(raw) >= PAYLOAD_ZLIB_MIN_BYTES:
        compressed = zlib.compress(raw, level=1)
        if len(compressed) < len(raw):
            return compressed, True
    return raw, False


class _StreamBody:
    """Bounded SSE-keepalive async byte iterator with eager pump cancellation on aclose()."""

    def __init__(
        self,
        chunk_queue: asyncio.Queue,
        pump_task: asyncio.Task,
        *,
        content_type: str,
        keepalive_interval: float | None = None,
    ):
        self._queue = chunk_queue
        self._pump_task = pump_task
        self._is_sse = 'text/event-stream' in (content_type or '').lower()
        self._keepalive = float(SSE_KEEPALIVE_INTERVAL if keepalive_interval is None else keepalive_interval)
        self._saw_eof = False
        self._closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        if self._closed or self._saw_eof:
            raise StopAsyncIteration
        while True:
            try:
                if self._is_sse:
                    chunk = await asyncio.wait_for(self._queue.get(), timeout=self._keepalive)
                else:
                    chunk = await self._queue.get()
            except asyncio.TimeoutError:
                if self._pump_task.done() and self._queue.empty():
                    self._saw_eof = True
                    await self.aclose()
                    raise StopAsyncIteration from None
                return b': keep-alive\n\n'
            if chunk is None:
                self._saw_eof = True
                await self.aclose()
                raise StopAsyncIteration
            return chunk

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._saw_eof and not self._pump_task.done():
                self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
        except BaseException:
            pass


def _pack(message: dict) -> bytes:
    body = json.dumps(message).encode()
    return b'\x00\x00\x00\x02\x00\x00\x00\x0c' + (12 + len(body)).to_bytes(4, 'big') + body


def _unpack(raw):
    import struct
    if isinstance(raw, str):
        return json.loads(raw)
    if len(raw) < 8:
        raise AdapterError('无效Jupyter帧')
    count = int.from_bytes(raw[:4], 'big')
    if not 1 <= count <= (len(raw) - 4) // 4:
        raise AdapterError('无效Jupyter帧偏移')
    offsets = struct.unpack('>' + 'I' * count, raw[4:4 * (count + 1)])
    if offsets[0] < 4 * (count + 1) or list(offsets) != sorted(offsets) or offsets[-1] > len(raw):
        raise AdapterError('无效Jupyter帧范围')
    return json.loads(raw[offsets[0]:offsets[1] if count > 1 else len(raw)])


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


def normalize_llm_config(patch: dict | None = None, base: dict | None = None) -> dict:
    merged = dict(DEFAULT_LLM_CONFIG)
    if isinstance(base, dict):
        for k in DEFAULT_LLM_CONFIG:
            if k in base and base[k] is not None:
                merged[k] = base[k]

    p = patch if isinstance(patch, dict) else {}
    preset_id = str(p.get('preset_id', merged['preset_id']) or 'custom').strip()
    if preset_id != 'custom':
        preset = _PRESET_MAP.get(preset_id)
        if not preset:
            raise ValueError(f'未知的模型预设：{preset_id}')
        merged['preset_id'] = preset_id
        preset_changed = (p.get('preset_id') is not None and p.get('preset_id') != (base or {}).get('preset_id'))
        if preset_changed or not merged.get('repo_id'):
            merged['repo_id'] = preset['repo_id']
        if preset_changed or not merged.get('filename'):
            merged['filename'] = preset['filename']
        if preset_changed or 'mmproj_filename' not in (base or {}):
            merged['mmproj_filename'] = preset.get('mmproj_filename') or ''
        if preset_changed or 'aux_filename' not in (base or {}):
            merged['aux_filename'] = preset.get('aux_filename') or ''
        if preset_changed or 'revision' not in (base or {}):
            merged['revision'] = preset.get('revision') or ''
        if preset_changed or not merged.get('model_alias'):
            merged['model_alias'] = preset['model_alias']
        if preset_changed and 'engine' not in p:
            merged['engine'] = preset.get('engine', 'llama_cpp')
        if preset_changed and 'ninfer_profile' not in p and preset.get('ninfer_profile'):
            merged['ninfer_profile'] = preset['ninfer_profile']
        if preset_changed and 'ctx_size' not in p:
            merged['ctx_size'] = preset.get('default_ctx_size', 32768)
        if preset_changed and 'kv_cache_type' not in p:
            if preset.get('default_kv_cache_type'):
                merged['kv_cache_type'] = preset['default_kv_cache_type']
            elif merged.get('engine') == 'llama_cpp' and merged.get('kv_cache_type') not in {'f16', 'q8_0', 'q4_0'}:
                merged['kv_cache_type'] = 'q8_0'
        if preset_changed and 'parallel' not in p and preset.get('default_parallel'):
            merged['parallel'] = preset['default_parallel']
        if preset_changed and 'enable_thinking' not in p and 'default_enable_thinking' in preset:
            merged['enable_thinking'] = bool(preset['default_enable_thinking'])
        if preset_changed and 'enable_vision' not in p and 'default_enable_vision' in preset:
            merged['enable_vision'] = bool(preset['default_enable_vision'])
        if preset_changed and 'gpu' not in p and preset.get('recommended_gpu'):
            merged['gpu'] = preset['recommended_gpu']
    else:
        merged['preset_id'] = 'custom'

    for str_key in (
        'engine', 'ninfer_profile', 'repo_id', 'revision', 'filename', 'aux_filename',
        'mmproj_filename', 'model_alias', 'gpu', 'mode', 'kv_cache_type', 'account_id',
        'hf_endpoint', 'frp_server_addr',
    ):
        if str_key in p and p[str_key] is not None:
            merged[str_key] = str(p[str_key]).strip()

    for secret_key in ('hf_token', 'frp_token'):
        if secret_key in p and p[secret_key] is not None:
            tok = str(p[secret_key]).strip()
            if tok != '__KEEP__':
                merged[secret_key] = tok

    engine = str(merged.get('engine') or 'llama_cpp').strip().lower()
    if engine not in {'llama_cpp', 'ninfer'}:
        raise ValueError('engine 仅支持 llama_cpp 或 ninfer')
    merged['engine'] = engine

    ninfer_profile = str(merged.get('ninfer_profile') or 'l4_sm89').strip().lower()
    if ninfer_profile not in {'l4_sm89', 'g4_sm120a'}:
        raise ValueError('ninfer_profile 仅支持 l4_sm89 或 g4_sm120a')
    merged['ninfer_profile'] = ninfer_profile

    merged['repo_id'] = validate_hf_repo_id(merged['repo_id'])
    merged['filename'] = validate_safe_relpath(merged['filename'])
    if (
        merged['repo_id'] == 'SPK1337/Qwen4-35B-A3B-Uncensored-Unsloth-NInfer-v3'
        and merged['filename'] == 'Qwen4-Heretic-V2-IQ4_XS-Vision-MTP-DFlash2-Q8_0.ninfer'
    ):
        merged['filename'] = 'Qwen4-35B-A3B-Heretic-V2-UD-IQ4_XS-MTP1207-Q5_K-DFlash2-Q8_0-Vision.ninfer'
    for opt_rel in ('mmproj_filename', 'aux_filename'):
        if merged.get(opt_rel):
            merged[opt_rel] = validate_safe_relpath(merged[opt_rel])
        else:
            merged[opt_rel] = ''

    rev = str(merged.get('revision') or '').strip()
    if rev and ('..' in rev or '/' in rev or '\\' in rev or any(ord(c) < 32 for c in rev)):
        raise ValueError('revision 包含非法字符')
    merged['revision'] = rev

    hf_ep = str(merged.get('hf_endpoint') or '').strip().rstrip('/')
    if hf_ep and hf_ep not in {'https://huggingface.co', 'https://hf-mirror.com'}:
        raise ValueError('hf_endpoint 仅支持 https://huggingface.co 或 https://hf-mirror.com')
    merged['hf_endpoint'] = hf_ep

    merged['model_alias'] = str(merged.get('model_alias') or 'qwen3.8-27b-uncensored').strip() or 'qwen3.8-27b-uncensored'
    merged['gpu'] = str(merged.get('gpu') or 'L4').strip().upper() or 'L4'
    mode = str(merged.get('mode') or 'temporary').strip().lower()
    if mode not in {'temporary', 'persistent'}:
        raise ValueError('mode 仅支持 temporary 或 persistent')
    merged['mode'] = mode

    try:
        idle_min = float(p.get('idle_minutes', merged['idle_minutes']))
    except (TypeError, ValueError) as exc:
        raise ValueError('idle_minutes 须为正数') from exc
    if not math.isfinite(idle_min) or idle_min < 1 or idle_min > 1440:
        raise ValueError('idle_minutes 须在 1 到 1440 分钟之间')
    merged['idle_minutes'] = int(idle_min) if idle_min.is_integer() else round(idle_min, 1)

    try:
        ctx_size = int(p.get('ctx_size', merged['ctx_size']))
    except (TypeError, ValueError) as exc:
        raise ValueError('ctx_size 须为整数') from exc
    if ctx_size < 1024 or ctx_size > 524288:
        raise ValueError('ctx_size 须在 1024 到 524288 之间')
    merged['ctx_size'] = ctx_size

    kv_type = str(merged.get('kv_cache_type') or 'q8_0').strip().lower()
    if kv_type not in {'f16', 'bf16', 'q8_0', 'q4_0', 'int8', 'fp8', 'nvfp4'}:
        raise ValueError('kv_cache_type 仅支持 f16、bf16、q8_0、q4_0、int8、fp8 或 nvfp4')
    merged['kv_cache_type'] = kv_type

    try:
        parallel = int(p.get('parallel', merged['parallel']))
    except (TypeError, ValueError) as exc:
        raise ValueError('parallel 须为整数') from exc
    if parallel < 1 or parallel > 16:
        raise ValueError('parallel 须在 1 到 16 之间')
    merged['parallel'] = parallel

    try:
        gpu_layers = int(p.get('gpu_layers', merged['gpu_layers']))
    except (TypeError, ValueError) as exc:
        raise ValueError('gpu_layers 须为整数') from exc
    if gpu_layers < 0 or gpu_layers > 999:
        raise ValueError('gpu_layers 须在 0 到 999 之间')
    merged['gpu_layers'] = gpu_layers

    for int_key, lo, hi, default_val in (
        ('expert_cache_mib', 0, 96000, 11500),
        ('host_cache_mib', 512, 65536, 4096),
        ('kv_resident', 0, 524288, 32768),
        ('draft_tokens', 1, 16, 6),
        ('frp_server_port', 1, 65535, 7000),
        ('frp_remote_port', 1, 65535, 7029),
    ):
        try:
            v = int(p.get(int_key, merged.get(int_key, default_val)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{int_key} 须为整数') from exc
        if v < lo or v > hi:
            raise ValueError(f'{int_key} 须在 {lo} 到 {hi} 之间')
        merged[int_key] = v

    for bool_key in ('enable_thinking', 'enable_vision', 'high_ram', 'use_drive_cache', 'frp_enabled'):
        if bool_key in p:
            merged[bool_key] = bool(p[bool_key])
        else:
            merged[bool_key] = bool(merged.get(bool_key, False))

    if merged.get('account_id'):
        merged['account_id'] = normalize_colab_account_id(merged['account_id'])

    policy = normalize_start_policy(
        merged['gpu'],
        gpu_strategy=p.get('gpu_strategy', merged.get('gpu_strategy', 'single')),
        fallback_gpus=p.get('fallback_gpus', merged.get('fallback_gpus')),
        min_vram_gb=p.get('min_vram_gb', merged.get('min_vram_gb', 24)),
        auto_retry=p.get('auto_retry', merged.get('auto_retry')),
        max_retries=p.get('max_retries', merged.get('max_retries')),
        retry_interval=p.get('retry_interval', merged.get('retry_interval')),
        min_retry_interval=0.0,
    )
    merged['gpu_strategy'] = policy['gpu_strategy']
    merged['fallback_gpus'] = policy['candidate_gpus']
    merged['min_vram_gb'] = policy['min_vram_gb']
    merged['auto_retry'] = bool(p.get('auto_retry', merged.get('auto_retry', False)))
    merged['max_retries'] = int(p.get('max_retries', merged.get('max_retries', 20)) or 20)
    merged['retry_interval'] = float(p.get('retry_interval', merged.get('retry_interval', 30)) or 30)
    return merged


def public_llm_config(cfg: dict) -> dict:
    out = {k: v for k, v in (cfg or {}).items() if k not in {'hf_token', 'frp_token'}}
    out['has_hf_token'] = bool(str((cfg or {}).get('hf_token') or '').strip())
    out['has_frp_token'] = bool(str((cfg or {}).get('frp_token') or '').strip())
    return out


class LlmRuntime:
    """Manages a dedicated Colab GPU runtime running llama-server on loopback port 18080."""

    def __init__(
        self,
        settings,
        emit=lambda *args: None,
        *,
        cu_ledger=None,
        protected_endpoints=None,
        scope='llm',
        active_runtimes_provider=None,
        data_dir: Path | str | None = None,
        drive=None,
        models_provider=None,
        wg_env_path: Path | str | None = None,
    ):
        self.settings = settings
        self.emit = emit
        self.cu_ledger = cu_ledger
        self.protected_endpoints = protected_endpoints
        self.scope = scope
        self.active_runtimes_provider = active_runtimes_provider
        self.drive = drive
        self.models_provider = models_provider
        self.oauth = OAuth(settings, 'colab')
        base_data = Path(data_dir or os.environ.get('DRAWING_DATA', str(ROOT / 'data')))
        self._base_data = base_data
        if wg_env_path is not None:
            self._wg_env_path = Path(wg_env_path)
        elif os.environ.get('DRAWING_COLAB_WG_ENV'):
            self._wg_env_path = Path(os.environ['DRAWING_COLAB_WG_ENV'])
        else:
            self._wg_env_path = base_data.parent / 'config' / 'private' / 'colab-wg.env'
        self.path = base_data / 'llm_runtime.json'
        self.config_path = base_data / 'llm_config.json'

        try:
            self.handle = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(self.handle, dict):
                raise ValueError()
        except FileNotFoundError:
            self.handle = {'state': 'off'}
        except (OSError, ValueError):
            raise AdapterError('llm_runtime.json 损坏；请保留原文件并人工核对 Colab 实例，禁止自动新申请') from None

        try:
            raw_cfg = json.loads(self.config_path.read_text(encoding='utf-8'))
            self._config = normalize_llm_config(raw_cfg)
        except Exception:
            self._config = dict(DEFAULT_LLM_CONFIG)

        self.lifecycle_lock = asyncio.Lock()
        self.kernel_lock = asyncio.Lock()
        self._proxy_pool_lock = asyncio.Lock()
        self._proxy_sem = asyncio.Semaphore(MAX_PROXY_KERNELS)
        self._proxy_idle: list[dict] = []
        self._proxy_all: set[str] = set()
        self._proxy_http_client: httpx.AsyncClient | None = None
        self._proxy_http_loop = None
        self._direct_http_client: httpx.AsyncClient | None = None
        self._direct_http_loop = None
        self._direct_wg_cooldown_until = 0.0
        self._prewarm_task: asyncio.Task | None = None
        self._active_requests = 0
        self._request_count = int(self.handle.get('request_count') or 0)
        self.last_activity = float(self.handle.get('last_activity') or self.handle.get('ready_at') or time.time())
        self._status_checked = 0.0
        self._health_checked = 0.0
        self._health_failures = 0
        self._status_lock = asyncio.Lock()
        self._quota = None
        self._quota_checked = 0.0
        self._quota_lock = asyncio.Lock()
        self._starting_task = None
        self._control_kernel_id = self.handle.get('kernel_id')
        self._kernel_verified_at = 0.0
        self._min_retry_interval = 15.0
        self._sleep = asyncio.sleep
        self._jitter_fn = random.uniform

    def get_config(self) -> dict:
        return public_llm_config(self._config)

    def update_config(self, patch: dict | None) -> dict:
        self._config = normalize_llm_config(patch, self._config)
        private_json(self.config_path, self._config)
        return self.get_config()

    def _save(self, **patch):
        self.handle.update(patch)
        private_json(self.path, self.handle)

    def _protected_endpoint_set(self) -> set[str]:
        if not self.protected_endpoints:
            return set()
        raw = self.protected_endpoints() if callable(self.protected_endpoints) else self.protected_endpoints
        return {str(ep).strip() for ep in (raw or ()) if ep}

    def _active_runtimes_snapshot(self) -> list[dict]:
        if callable(self.active_runtimes_provider):
            return list(self.active_runtimes_provider() or [])
        ep = self.handle.get('endpoint')
        return [{
            'scope': self.scope,
            'account_id': self._effective_account_id(),
            'gpu': self.handle.get('actual_gpu') or self.handle.get('gpu'),
            'model': self.handle.get('model_alias') or self._config.get('model_alias'),
            'endpoint': ep,
            'active': bool(ep),
        }]

    def _effective_account_id(self, account_id: str | None = None) -> str:
        if account_id is not None and str(account_id).strip() != '':
            return normalize_colab_account_id(account_id)
        if self.handle.get('endpoint') or self.handle.get('state') in (_ACTIVE_LLM_STATES | {'disconnected'}):
            bound = self.handle.get('colab_account')
            if bound:
                try:
                    return normalize_colab_account_id(bound)
                except ValueError:
                    pass
        cfg_aid = self._config.get('account_id')
        if cfg_aid:
            try:
                return normalize_colab_account_id(cfg_aid)
            except ValueError:
                pass
        return self.oauth.active_account_id

    def touch_activity(self, at=None, *, persist=False):
        ts = time.time() if at is None else float(at)
        self.last_activity = ts if at is not None else max(self.last_activity, ts)
        if persist and self.handle.get('state') not in {None, 'off'}:
            self._save(last_activity=self.last_activity)
        return self.last_activity

    async def _event(self, state=None, message=None):
        if state:
            self._save(state=state)
        if message:
            logs = self.handle.get('logs', [])[-199:] + [{'time': time.time(), 'message': message, 'state': self.handle.get('state')}]
            self._save(logs=logs, message=message)
        res = self.emit('llm_runtime', {**self._public(), **({'message': message} if message else {})})
        if inspect.isawaitable(res):
            await res

    def _public(self) -> dict:
        h = self.handle
        return {
            **{
                k: h.get(k) for k in (
                    'state', 'gpu', 'mode', 'engine', 'endpoint', 'started_at', 'ready_at', 'stopped_at',
                    'stop_reason', 'stop_trigger', 'disconnected_at', 'error', 'actual_gpu',
                    'memory_used', 'memory_total', 'message', 'gpu_strategy', 'candidate_gpus',
                    'min_vram_gb', 'retry_attempt', 'retry_max', 'retry_interval',
                    'next_retry_at', 'current_target_gpu', 'model_alias', 'repo_id', 'filename',
                    'loaded_models', 'high_ram',
                )
            },
            'colab_account': h.get('colab_account') or self._effective_account_id(),
            'active_colab_account': self.oauth.active_account_id,
            'last_activity': h.get('last_activity') if h.get('last_activity') is not None else self.last_activity,
            'runtime_id': h.get('endpoint'),
            'instance_id': h.get('endpoint'),
            'logs': h.get('logs', []),
            'request_count': self._request_count,
            'active_requests': self._active_requests,
            'config': self.get_config(),
            'openai_base_path': '/api/llm/v1',
            'unified_base_path': '/v1',
        }

    def _mark_disconnected(self, reason: str) -> bool:
        disconnected_at = self.handle.get('disconnected_at') or time.time()
        changed = self.handle.get('state') != 'disconnected' or self.handle.get('error') != reason
        if changed and self.cu_ledger is not None:
            self.cu_ledger.end_session(self.scope, reason='disconnected', ended_at=disconnected_at)
        self._schedule_close_proxy_pool()
        self._control_kernel_id = None
        self._kernel_verified_at = 0.0
        self._save(
            state='disconnected',
            error=reason,
            message=reason,
            memory_used=None,
            memory_total=None,
            disconnected_at=disconnected_at,
        )
        return changed

    async def _tun(self, method, path, params=None, headers=None, account_id: str | None = None):
        aid = self._effective_account_id(account_id)
        token = await self.oauth.token(account_id=aid)
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=60) as client:
                    r = await client.request(
                        method,
                        TUNNEL + path,
                        params={'authuser': '0', **(params or {})},
                        headers={
                            'Authorization': 'Bearer ' + token,
                            'Accept': 'application/json',
                            'X-Colab-Client-Agent': 'colab-cli',
                            **(headers or {}),
                        },
                    )
            except httpx.HTTPError:
                raise TunnelRequestError(
                    'Colab隧道网络异常，操作结果可能未知；保留实例句柄后协调',
                    status_code=None,
                    payload=None,
                    kind='network',
                ) from None
            if r.status_code == 401 and attempt == 0:
                token = await self.oauth.token(force=True, account_id=aid)
                continue
            if r.status_code >= 400:
                raise _classify_http_error(r.status_code, r.text)
            text = _strip_xssi(r.text)
            try:
                return json.loads(text) if text.strip() else {}
            except ValueError:
                raise TunnelRequestError('Colab隧道返回无效JSON', status_code=r.status_code, kind='http') from None

    async def _assignments(self, account_id: str | None = None):
        data = await self._tun('GET', '/tun/m/assignments', account_id=account_id)
        return data if isinstance(data, list) else data.get('assignments', [])

    async def gpus(self, account_id: str | None = None):
        aid = self._effective_account_id(account_id)
        info = await self._tun('GET', '/tun/m/ccu-info', account_id=aid)
        if isinstance(info, list):
            info = dict(zip(('currentBalance', 'consumptionRateHourly', 'assignmentsCount', 'eligibleGpus', 'unused4', 'unused5', 'eligibleTpus'), info))
        quota_snapshot = {
            'balance': info.get('currentBalance'),
            'consumption_rate': info.get('consumptionRateHourly'),
            'assignments_count': info.get('assignmentsCount'),
            'account_id': aid,
            'updated_at': time.time(),
        }
        if aid == self._effective_account_id():
            self._quota = quota_snapshot
            self._quota_checked = time.monotonic()
        if self.cu_ledger is not None:
            self.cu_ledger.record_sample(
                aid,
                info.get('currentBalance'),
                info.get('consumptionRateHourly'),
                info.get('assignmentsCount'),
                active_runtimes=self._active_runtimes_snapshot(),
            )
        return {
            'gpus': [{'id': str(g).upper(), 'name': str(g).upper(), 'eligible': True} for g in info.get('eligibleGpus', [])],
            'balance': info.get('currentBalance'),
            'consumption_rate': info.get('consumptionRateHourly'),
            'assignments_count': info.get('assignmentsCount'),
            'cpu_available': True,
            'account_id': aid,
        }

    async def quota(self, force=False):
        aid = self._effective_account_id()
        same_account = self._quota is not None and (self._quota.get('account_id') in (None, aid))
        if not force and same_account and time.monotonic() - self._quota_checked < 60:
            return dict(self._quota)
        async with self._quota_lock:
            same_account = self._quota is not None and (self._quota.get('account_id') in (None, aid))
            if not force and same_account and time.monotonic() - self._quota_checked < 60:
                return dict(self._quota)
            if not self.oauth.path_for(aid).is_file():
                return None
            try:
                await self.gpus(account_id=aid)
            except Exception:
                pass
            return dict(self._quota) if (self._quota and self._quota.get('account_id') in (None, aid)) else None

    def _proxy(self, assignment: dict, *, force_token: bool = False):
        p = assignment.get('runtimeProxyInfo') or {}
        if not p.get('url') or not p.get('token'):
            raise AdapterError('Colab实例缺少代理连接信息')
        new_url = p['url'].rstrip('/')
        now = time.time()
        cur_expires = float(self.handle.get('proxy_expires_at') or 0.0)
        if (
            not force_token
            and self.handle.get('endpoint') == assignment['endpoint']
            and self.handle.get('proxy_url') == new_url
            and self.handle.get('proxy_token')
            and cur_expires > now + 600.0
        ):
            return
        self._save(
            endpoint=assignment['endpoint'],
            proxy_url=new_url,
            proxy_token=p['token'],
            proxy_expires_at=now + int(p.get('tokenExpiresInSeconds') or 3600),
        )

    async def _connection(self) -> tuple[str, str]:
        if not self.handle.get('endpoint'):
            raise AdapterError('大模型 GPU 尚未启动')
        if self.handle.get('proxy_token') and self.handle.get('proxy_expires_at', 0) > time.time() + 120:
            return self.handle['proxy_url'], self.handle['proxy_token']
        matched = next((a for a in await self._assignments() if a.get('endpoint') == self.handle['endpoint']), None)
        if not matched:
            self._mark_disconnected('Colab LLM 运行时已回收或释放')
            await self._event('disconnected', 'Colab LLM 运行时已回收或释放')
            raise AdapterError('Colab LLM 运行时已回收或释放')
        self._proxy(matched)
        return self.handle['proxy_url'], self.handle['proxy_token']

    def reserve_start(self, payload: dict | None = None):
        if self.lifecycle_lock.locked() or self.handle.get('endpoint') or self.handle.get('state') in _ACTIVE_LLM_STATES:
            raise AdapterError('大模型机器正在运行、启动或待协调，禁止重复申请')
        if payload:
            self.update_config(payload)
        cfg = self._config
        aid = self._effective_account_id(cfg.get('account_id') or None)
        policy = normalize_start_policy(
            cfg['gpu'],
            gpu_strategy=cfg['gpu_strategy'],
            fallback_gpus=cfg['fallback_gpus'],
            min_vram_gb=cfg['min_vram_gb'],
            auto_retry=cfg['auto_retry'],
            max_retries=cfg['max_retries'],
            retry_interval=cfg['retry_interval'],
            min_retry_interval=self._min_retry_interval,
        )
        compat_gpus = validate_ninfer_gpu_compatibility(
            cfg,
            [policy['gpu']] if policy['gpu_strategy'] == 'single' else policy['candidate_gpus'],
            gpu_strategy=policy['gpu_strategy'],
        )
        if policy['gpu_strategy'] == 'fallback':
            policy['candidate_gpus'] = compat_gpus
            policy['gpu'] = compat_gpus[0]
        now = time.time()
        self._schedule_close_proxy_pool()
        self._control_kernel_id = None
        self._kernel_verified_at = 0.0
        self.handle = {
            'state': 'allocating',
            'gpu': policy['gpu'],
            'mode': cfg['mode'],
            'engine': cfg.get('engine', 'llama_cpp'),
            'high_ram': bool(cfg.get('high_ram')),
            'colab_account': aid,
            'gpu_strategy': policy['gpu_strategy'],
            'candidate_gpus': policy['candidate_gpus'],
            'min_vram_gb': policy['min_vram_gb'],
            'retry_attempt': 0,
            'retry_max': policy['retry_max'],
            'retry_interval': policy['retry_interval'],
            'next_retry_at': None,
            'current_target_gpu': policy['gpu'],
            'model_alias': cfg['model_alias'],
            'repo_id': cfg['repo_id'],
            'filename': cfg['filename'],
            'started_at': now,
            'ready_at': None,
            'stopped_at': None,
            'stop_reason': None,
            'stop_trigger': None,
            'last_activity': now,
            'error': None,
            'message': '正在核对大模型 GPU 可用性',
            'logs': [{'time': now, 'state': 'allocating', 'message': '正在核对大模型 GPU 可用性'}],
        }
        self.last_activity = now
        self._save()
        return self._public()

    async def _build_boot_config(self, cfg: dict) -> dict:
        engine = str(cfg.get('engine') or 'llama_cpp').strip().lower()
        preset = _PRESET_MAP.get(cfg.get('preset_id') or '') or {}
        boot_cfg = {
            'engine': engine,
            'ninfer_profile': cfg.get('ninfer_profile') or 'l4_sm89',
            'repo_id': cfg['repo_id'],
            'revision': cfg.get('revision') or None,
            'filename': cfg['filename'],
            'aux_filename': cfg.get('aux_filename') or None,
            'mmproj_filename': cfg.get('mmproj_filename') or None,
            'model_alias': cfg['model_alias'],
            'ctx_size': cfg['ctx_size'],
            'kv_cache_type': cfg['kv_cache_type'],
            'parallel': cfg['parallel'],
            'gpu_layers': cfg['gpu_layers'],
            'enable_thinking': cfg['enable_thinking'],
            'enable_vision': cfg['enable_vision'],
            'hf_token': cfg.get('hf_token') or None,
            'hf_endpoint': cfg.get('hf_endpoint') or None,
            'expert_cache_mib': cfg.get('expert_cache_mib', 11500),
            'host_cache_mib': cfg.get('host_cache_mib', 4096),
            'kv_resident': cfg.get('kv_resident', 32768),
            'draft_tokens': cfg.get('draft_tokens', 6),
            'expected_sha256': preset.get('expected_sha256') or None,
            'aux_sha256': preset.get('aux_sha256') or None,
            'frp_enabled': bool(cfg.get('frp_enabled')),
            'frp_server_addr': cfg.get('frp_server_addr') or None,
            'frp_server_port': cfg.get('frp_server_port', 7000),
            'frp_remote_port': cfg.get('frp_remote_port', 7029),
            'frp_token': cfg.get('frp_token') or None,
        }
        wg_env = self._read_wg_env()
        if wg_env.get('COLAB_WG_PRIVATE_KEY') and wg_env.get('COLAB_WG_SERVER_PUBKEY') and wg_env.get('COLAB_WG_ENDPOINT'):
            boot_cfg['wg_address'] = wg_env.get('COLAB_WG_ADDRESS') or '10.0.0.41/32'
            boot_cfg['wg_endpoint'] = wg_env['COLAB_WG_ENDPOINT']
            boot_cfg['wg_server_pubkey'] = wg_env['COLAB_WG_SERVER_PUBKEY']
            boot_cfg['wg_private_key'] = wg_env['COLAB_WG_PRIVATE_KEY']
            boot_cfg['wg_preshared_key'] = wg_env.get('COLAB_WG_PRESHARED_KEY') or ''

        drive_obj = self.drive() if callable(self.drive) else self.drive
        if cfg.get('use_drive_cache', True) and drive_obj and drive_obj.is_configured() and callable(self.models_provider):
            try:
                rows = [r for r in (self.models_provider() or []) if isinstance(r, dict) and (r.get('drive_file_id') or r.get('file_id'))]
                by_name = {}
                for r in rows:
                    fn = PurePosixPath(str(r.get('filename') or r.get('name') or '')).name
                    if fn:
                        # Prefer kind='llm' rows when multiple exist
                        if fn not in by_name or r.get('kind') == 'llm':
                            by_name[fn] = r
                m_base = PurePosixPath(cfg['filename'].replace('\\', '/')).name
                mm_base = PurePosixPath(str(cfg.get('mmproj_filename') or '').replace('\\', '/')).name if cfg.get('mmproj_filename') else ''
                aux_base = PurePosixPath(str(cfg.get('aux_filename') or '').replace('\\', '/')).name if cfg.get('aux_filename') else ''

                m_row = by_name.get(m_base)
                mm_row = by_name.get(mm_base) if (mm_base and cfg.get('enable_vision')) else None
                aux_row = by_name.get(aux_base) if aux_base else None
                if m_row or mm_row or aux_row:
                    boot_cfg['drive_token'] = await drive_obj.access_token()
                    if m_row:
                        boot_cfg['drive_file_id'] = m_row.get('drive_file_id') or m_row.get('file_id')
                    if mm_row:
                        boot_cfg['mmproj_drive_file_id'] = mm_row.get('drive_file_id') or mm_row.get('file_id')
                    if aux_row:
                        boot_cfg['aux_drive_file_id'] = aux_row.get('drive_file_id') or aux_row.get('file_id')
            except Exception as exc:
                log.warning('Drive LLM cache lookup skipped: %s', exc)
        return boot_cfg

    async def start(self, payload: dict | None = None, *, reserved: bool = False):
        if not reserved:
            self.reserve_start(payload)
        async with self.lifecycle_lock:
            self._starting_task = asyncio.current_task()
            post_inflight = False
            try:
                cfg = dict(self._config)
                aid = self._effective_account_id(cfg.get('account_id') or None)
                policy = {
                    'gpu': str(self.handle.get('gpu') or cfg['gpu']).upper(),
                    'gpu_strategy': self.handle.get('gpu_strategy') or cfg['gpu_strategy'],
                    'candidate_gpus': list(self.handle.get('candidate_gpus') or [cfg['gpu']]),
                    'min_vram_gb': float(self.handle.get('min_vram_gb') or 0.0),
                    'retry_max': int(self.handle.get('retry_max') or 0),
                    'retry_interval': float(self.handle.get('retry_interval') if self.handle.get('retry_interval') is not None else 30.0),
                }
                available = await self.gpus(account_id=aid)
                eligible_ids = [str(r['id']).upper() for r in (available.get('gpus') or []) if r.get('eligible', True)]
                primary_gpu = policy['gpu']
                if primary_gpu == 'CPU':
                    candidates = ['CPU']
                elif policy['gpu_strategy'] == 'single':
                    validate_ninfer_gpu_compatibility(cfg, [primary_gpu], gpu_strategy='single')
                    if primary_gpu not in eligible_ids:
                        raise TunnelRequestError('所选 GPU 不在当前账号真实可用列表中', kind='http')
                    candidates = [primary_gpu]
                else:
                    min_vram = policy['min_vram_gb']
                    use_hr = bool(cfg.get('high_ram'))
                    compat_candidates = validate_ninfer_gpu_compatibility(
                        cfg, policy['candidate_gpus'], gpu_strategy='fallback'
                    )
                    candidates = [
                        g for g in compat_candidates
                        if g in eligible_ids and (min_vram <= 0 or effective_gpu_vram_gb(g, use_hr) >= min_vram)
                    ]
                    if not candidates:
                        raise TunnelRequestError(f'当前账号没有满足显存要求（≥ {min_vram:g} GB）的可用 GPU', kind='http')
                self._save(candidate_gpus=candidates, colab_account=aid, session_start_balance=available.get('balance'))

                baseline_rows = await self._assignments(account_id=aid)
                baseline_endpoints = {
                    a.get('endpoint') for a in baseline_rows if isinstance(a, dict) and a.get('endpoint')
                }
                self._save(baseline_endpoints=sorted(baseline_endpoints))
                start_balance = available.get('balance')

                assigned = None
                target_gpu = candidates[0]
                retry_max = max(0, policy['retry_max'])
                retry_interval = max(0.0, policy['retry_interval'])

                for attempt in range(retry_max + 1):
                    target_gpu = candidates[attempt % len(candidates)]
                    request_id = str(uuid.uuid4())
                    params = {'nbh': request_id.replace('-', '_').ljust(44, '.')}
                    if target_gpu != 'CPU':
                        params.update(variant='GPU', accelerator=target_gpu)
                    if cfg.get('high_ram') and target_gpu not in HIGH_RAM_FIXED_GPUS:
                        params['shape'] = 'hm'
                    self._save(
                        gpu=target_gpu,
                        current_target_gpu=target_gpu,
                        retry_attempt=attempt,
                        next_retry_at=None,
                        request_id=request_id,
                        assign_params=params,
                        session_start_balance=available.get('balance'),
                        colab_account=aid,
                    )
                    if attempt == 0:
                        await self._event('allocating', f'正在申请大模型 Colab 运行时（{target_gpu}）')
                    else:
                        await self._event('allocating', f'第 {attempt + 1}/{retry_max + 1} 次尝试申请 {target_gpu} 运行时')

                    post_inflight = False
                    try:
                        first = await self._tun('GET', '/tun/m/assign', params, account_id=aid)
                        if isinstance(first, dict) and first.get('endpoint'):
                            assigned = first
                        else:
                            if not isinstance(first, dict) or not first.get('token'):
                                raise _classify_assign_payload(first, is_post=False)
                            post_inflight = True
                            self._save(state='allocation_unknown')
                            assigned = await self._tun(
                                'POST',
                                '/tun/m/assign',
                                params,
                                {'X-Goog-Colab-Token': first['token']},
                                account_id=aid,
                            )
                            if not isinstance(assigned, dict) or not assigned.get('endpoint'):
                                raise _classify_assign_payload(assigned, is_post=True)
                            post_inflight = False
                        break
                    except TunnelRequestError as exc:
                        if post_inflight or exc.kind in {'capacity', 'network'}:
                            try:
                                live_rows = await self._assignments(account_id=aid)
                            except AdapterError:
                                live_rows = None
                            if live_rows is None:
                                if post_inflight:
                                    raise TunnelRequestError(
                                        '分配请求后无法连接 Colab 对账接口，运行状态未知，请人工核对后再试',
                                        kind='unknown',
                                    ) from exc
                            else:
                                protected = self._protected_endpoint_set()
                                new_rows = [
                                    a for a in live_rows
                                    if isinstance(a, dict)
                                    and a.get('endpoint')
                                    and a.get('endpoint') not in baseline_endpoints
                                    and a.get('endpoint') not in protected
                                ]
                                if new_rows:
                                    matched_new = new_rows[0]
                                    proxy_info = matched_new.get('runtimeProxyInfo') or {}
                                    if proxy_info.get('url') and proxy_info.get('token'):
                                        assigned = matched_new
                                        post_inflight = False
                                        self._save(state='allocating', current_target_gpu=target_gpu)
                                        await self._event(
                                            'allocating',
                                            f'远端对账发现已分配的 LLM 实例（{matched_new.get("endpoint")}），直接接管',
                                        )
                                        break
                                    raise TunnelRequestError(
                                        '远端对账发现未完整就绪的 LLM 实例句柄，请人工核对后再试',
                                        kind='unknown',
                                    ) from exc
                                post_inflight = False

                        if exc.kind in {'auth', 'rate_limit', 'quota', 'http', 'unknown'}:
                            raise
                        if attempt >= retry_max:
                            raise TunnelRequestError(
                                f'{target_gpu} 暂无空闲算力（已尝试 {retry_max + 1} 次均未成功）：{exc}',
                                status_code=exc.status_code,
                                payload=exc.payload,
                                kind=exc.kind,
                            ) from exc

                        jitter = float(self._jitter_fn(0.0, 2.0)) if retry_interval > 0 else 0.0
                        delay = max(0.0, retry_interval + jitter)
                        next_gpu = candidates[(attempt + 1) % len(candidates)]
                        next_at = time.time() + delay
                        msg = (
                            f'{target_gpu} 暂无空闲算力，{int(round(delay))} 秒后进行第 '
                            f'{attempt + 2}/{retry_max + 1} 次自动抢卡（目标：{next_gpu}）'
                        )
                        self._save(
                            state='waiting_for_capacity',
                            retry_attempt=attempt + 1,
                            next_retry_at=next_at,
                            current_target_gpu=next_gpu,
                            error=None,
                        )
                        await self._event('waiting_for_capacity', msg)
                        await self._sleep(delay)

                self._save(next_retry_at=None, current_target_gpu=target_gpu)
                self._proxy(assigned)
                if self.cu_ledger is not None:
                    self.cu_ledger.bind_endpoint(
                        self.scope,
                        assigned['endpoint'],
                        gpu=target_gpu,
                        model=cfg['model_alias'],
                        account_id=aid,
                        start_balance=start_balance,
                    )

                engine = str(cfg.get('engine') or 'llama_cpp').strip().lower()
                engine_label = 'NInfer' if engine == 'ninfer' else 'llama.cpp'
                bin_label = 'ninfer-serve' if engine == 'ninfer' else 'llama-server (CUDA 12.8)'
                await self._event('bootstrapping', f'大模型运行时已分配，正在准备 {engine_label} CUDA 环境')
                code = (ROOT / 'colab' / 'llm_bootstrap.py').read_text(encoding='utf-8')
                stage_messages = {
                    'binary': ('downloading_binary', f'正在安装或校验 {bin_label}'),
                    'model': ('downloading_model', f'正在拉取模型权重：{PurePosixPath(cfg["filename"]).name}'),
                    'starting': ('starting_llm', f'正在加载 {cfg["model_alias"]} 至显存并启动 OpenAI API'),
                }

                async def _on_stdout_line(line: str):
                    if line.startswith('LLM_STAGE:'):
                        stage_key = line[len('LLM_STAGE:'):].strip()
                        if stage_key in stage_messages:
                            st_name, st_msg = stage_messages[stage_key]
                            await self._event(st_name, st_msg)

                boot_cfg = await self._build_boot_config(cfg)
                result = await self.execute(
                    code + '\nbootstrap_llm(' + repr(boot_cfg) + ')',
                    timeout=1800,
                    on_line=_on_stdout_line,
                )
                if result.get('executionError'):
                    err = result['executionError']
                    detail = f"{err.get('name', 'Error')}: {err.get('value', '')}".strip(': ')
                    raise AdapterError(f'大模型服务启动失败：{detail or "请检查启动日志"}')

                ready_line = next((v for v in result['stdout'].splitlines() if v.startswith('LLM_READY:')), None)
                if not ready_line:
                    raise AdapterError(f'{bin_label} 就绪信号缺失，请检查启动日志')
                ready_info = json.loads(ready_line[len('LLM_READY:'):])
                mem_patch = {}
                try:
                    used, total = str(ready_info.get('memory') or '').splitlines()[0].split(',')
                    mem_patch.update(memory_used=int(used.strip()) * 1024**2, memory_total=int(total.strip()) * 1024**2)
                except (ValueError, IndexError):
                    pass

                ready_ts = time.time()
                self.last_activity = ready_ts
                self._health_failures = 0
                self._save(
                    engine=ready_info.get('engine') or engine,
                    actual_gpu=ready_info.get('gpu') or target_gpu,
                    loaded_models=ready_info.get('models') or [cfg['model_alias']],
                    model_alias=cfg['model_alias'],
                    repo_id=cfg['repo_id'],
                    filename=cfg['filename'],
                    error=None,
                    disconnected_at=None,
                    ready_at=ready_ts,
                    last_activity=ready_ts,
                    next_retry_at=None,
                    stopped_at=None,
                    stop_reason=None,
                    stop_trigger=None,
                    **mem_patch,
                )
                try:
                    await asyncio.wait_for(self.quota(force=True), timeout=8)
                except Exception:
                    pass
                await self._event('ready', f'大模型 {cfg["model_alias"]} 已就绪（OpenAI API 可用）')
                self._schedule_prewarm()
                return self._public()
            except BaseException as exc:
                state = 'allocation_unknown' if (post_inflight and not self.handle.get('endpoint')) else 'error'
                if self.cu_ledger is not None and not self.handle.get('endpoint') and not post_inflight:
                    try:
                        self.cu_ledger.end_session(self.scope, reason='cancelled' if isinstance(exc, asyncio.CancelledError) else 'failed')
                    except Exception as ledger_exc:
                        log.warning('Failed to end LLM CU session on start failure: %s', ledger_exc)
                self._save(
                    next_retry_at=None,
                    error='启动被取消' if isinstance(exc, asyncio.CancelledError) else str(exc) if isinstance(exc, AdapterError) else '大模型启动失败，请检查连接与日志',
                )
                await self._event(state, self.handle['error'])
                raise
            finally:
                self._starting_task = None

    async def restart_server(self):
        async with self.lifecycle_lock:
            if not self.handle.get('endpoint'):
                raise AdapterError('大模型 GPU 尚未启动')
            cfg = dict(self._config)
            engine = str(cfg.get('engine') or 'llama_cpp').strip().lower()
            bin_label = 'ninfer-serve' if engine == 'ninfer' else 'llama-server'
            await self._event('starting_llm', f'重启 {bin_label} 服务，保留 GPU 与已缓存权重')
            code = (ROOT / 'colab' / 'llm_bootstrap.py').read_text(encoding='utf-8')
            boot_cfg = await self._build_boot_config(cfg)
            result = await self.execute(code + '\nrestart_llm(' + repr(boot_cfg) + ')', timeout=600)
            if result.get('executionError'):
                err = result['executionError']
                detail = f"{err.get('name', 'Error')}: {err.get('value', '')}".strip(': ')
                msg = f'{bin_label} 重启失败：{detail}' if detail else f'{bin_label} 重启失败'
                await self._event('error', msg)
                raise AdapterError(msg)
            ready_line = next((v for v in result['stdout'].splitlines() if v.startswith('LLM_READY:')), None)
            if not ready_line:
                msg = f'{bin_label} 重启完成但未返回就绪信号，请检查启动日志'
                await self._event('error', msg)
                raise AdapterError(msg)
            ready_info = json.loads(ready_line[len('LLM_READY:'):])
            mem_patch = {}
            if ready_info.get('gpu'):
                mem_patch['actual_gpu'] = ready_info['gpu']
            try:
                used, total = str(ready_info.get('memory') or '').splitlines()[0].split(',')
                mem_patch.update(memory_used=int(used.strip()) * 1024**2, memory_total=int(total.strip()) * 1024**2)
            except (ValueError, IndexError):
                pass
            ready_ts = time.time()
            self.last_activity = ready_ts
            self._health_failures = 0
            self._save(
                engine=ready_info.get('engine') or engine,
                ready_at=ready_ts,
                last_activity=ready_ts,
                model_alias=cfg['model_alias'],
                repo_id=cfg['repo_id'],
                filename=cfg['filename'],
                loaded_models=ready_info.get('models') or [cfg['model_alias']],
                error=None,
                disconnected_at=None,
                stopped_at=None,
                stop_reason=None,
                stop_trigger=None,
                **mem_patch,
            )
            await self._event('ready', f'{bin_label} 重启完成，{cfg["model_alias"]} 已就绪')
            self._schedule_prewarm()
            return await self.status()

    async def reset(self):
        """Force reset LLM runtime state to off while protecting Draw and external instances."""
        async with self.lifecycle_lock:
            try:
                rows = await self._assignments()
            except Exception:
                rows = []
            owned = self.handle.get('endpoint')
            protected = self._protected_endpoint_set()
            baseline = set(self.handle.get('baseline_endpoints') or [])
            targets = []
            if owned:
                if owned not in protected and any(a.get('endpoint') == owned for a in rows):
                    targets = [owned]
            elif self.handle.get('state') == 'allocation_unknown' or 'baseline_endpoints' in self.handle:
                targets = [
                    a.get('endpoint') for a in rows
                    if a.get('endpoint') and a.get('endpoint') not in protected and a.get('endpoint') not in baseline
                ]
            for endpoint in targets:
                try:
                    path = '/tun/m/unassign/' + quote(endpoint, safe='')
                    c = await self._tun('GET', path)
                    if c.get('token'):
                        await self._tun('POST', path, headers={'X-Goog-Colab-Token': c['token']})
                except Exception:
                    pass
            if self.cu_ledger is not None:
                self.cu_ledger.end_session(self.scope, reason='manual_reset')
            prev_logs = list(self.handle.get('logs') or [])[-180:]
            self.handle = {
                'state': 'off',
                'stopped_at': time.time(),
                'stop_reason': '手动复位大模型状态并清理残留实例',
                'stop_trigger': 'manual_reset',
                'logs': prev_logs,
            }
            self._health_failures = 0
            self._control_kernel_id = None
            self._kernel_verified_at = 0.0
            await self._close_proxy_pool()
            await self._event('off', '已完成大模型状态复位与残留清理')
            return self._public()

    async def stop(self, *, reason=None, trigger='manual', require_ready=False):
        if require_ready and self.handle.get('state') != 'ready':
            return self._public()
        starting = self._starting_task
        if starting and starting is not asyncio.current_task() and not starting.done():
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)
        async with self.lifecycle_lock:
            if require_ready and self.handle.get('state') != 'ready':
                return self._public()
            reason_text = reason or ('空闲超时自动关机' if trigger == 'idle_watchdog' else '手动关机')
            endpoint = self.handle.get('endpoint')
            protected = self._protected_endpoint_set()
            baseline = set(self.handle.get('baseline_endpoints') or [])
            if not endpoint:
                if self.handle.get('state') == 'allocation_unknown':
                    try:
                        rows = await self._assignments()
                    except Exception:
                        rows = []
                    orphan_rows = [
                        a for a in rows
                        if a.get('endpoint') and a.get('endpoint') not in protected and a.get('endpoint') not in baseline
                    ]
                    if not orphan_rows:
                        if self.cu_ledger is not None:
                            self.cu_ledger.end_session(self.scope, reason=trigger)
                        prev_logs = list(self.handle.get('logs') or [])[-180:]
                        self.handle = {
                            'state': 'off',
                            'stopped_at': time.time(),
                            'stop_reason': reason_text,
                            'stop_trigger': trigger,
                            'logs': prev_logs,
                        }
                        await self._event('off', '已确认无大模型残留实例，状态已复位')
                        return self._public()
                    raise AdapterError('分配结果未知，请先复位核对再关闭')
                if self.cu_ledger is not None:
                    self.cu_ledger.end_session(self.scope, reason=trigger)
                if self.handle.get('state') != 'off':
                    prev_logs = list(self.handle.get('logs') or [])[-180:]
                    self.handle = {
                        'state': 'off',
                        'stopped_at': time.time(),
                        'stop_reason': reason_text,
                        'stop_trigger': trigger,
                        'logs': prev_logs,
                    }
                    await self._event('off', f'已停止大模型运行时（{reason_text}）')
                else:
                    await self._event('off')
                return self._public()

            log.info('Stopping LLM runtime %s (trigger=%s, reason=%s)', endpoint, trigger, reason_text)
            await self._event('stopping', f'正在关闭大模型 Colab 运行时（{reason_text}）')
            rows = await self._assignments()
            if endpoint not in protected and any(a.get('endpoint') == endpoint for a in rows):
                path = '/tun/m/unassign/' + quote(endpoint, safe='')
                confirmation = await self._tun('GET', path)
                if not confirmation.get('token'):
                    raise AdapterError('Colab未返回释放确认令牌')
                await self._tun('POST', path, headers={'X-Goog-Colab-Token': confirmation['token']})
                if any(a.get('endpoint') == endpoint for a in await self._assignments()):
                    raise AdapterError('Colab尚未确认释放，保留句柄，请重试关闭')
            if self.cu_ledger is not None:
                self.cu_ledger.end_session(self.scope, reason=trigger)
            prev_logs = list(self.handle.get('logs') or [])[-180:]
            self.handle = {
                'state': 'off',
                'stopped_at': time.time(),
                'stop_reason': reason_text,
                'stop_trigger': trigger,
                'logs': prev_logs,
            }
            self._health_failures = 0
            self._control_kernel_id = None
            self._kernel_verified_at = 0.0
            await self._close_proxy_pool()
            await self._event('off', f'大模型 Colab 运行时已确认释放（{reason_text}）')
            try:
                await asyncio.wait_for(self.quota(force=True), timeout=8)
            except Exception:
                pass
            return await self.status()

    async def _run_health_probe_code(self, code: str) -> dict:
        if 'execute' not in self.__dict__ and self.handle.get('proxy_url') and self.handle.get('proxy_token'):
            url = self.handle['proxy_url']
            token = self.handle['proxy_token']
            slot = None
            async with self._proxy_pool_lock:
                for idx in range(len(self._proxy_idle) - 1, -1, -1):
                    cand = self._proxy_idle[idx]
                    if isinstance(cand, dict) and _ws_is_open(cand.get('ws')) and cand.get('url') == url:
                        slot = self._proxy_idle.pop(idx)
                        slot['token'] = token
                        break
            if slot is not None:
                healthy = False
                try:
                    res = await self._run_proxy_cell_slot(slot, url, token, code, timeout=15.0)
                    healthy = res.get('executionError') is None
                    return res
                except Exception:
                    healthy = False
                finally:
                    await asyncio.shield(self._release_proxy_slot(slot, healthy=healthy, url=url, token=token, allow_prewarm=False))
        return await self.execute(code, timeout=25, activity=False)

    async def ensure_ready(self) -> bool:
        st = self.handle.get('state')
        if st == 'ready':
            return True
        if st == 'disconnected' and self.handle.get('endpoint'):
            self._status_checked = 0.0
            self._health_checked = 0.0
            try:
                await self.status()
            except Exception:
                return False
            return self.handle.get('state') == 'ready'
        return False

    async def status(self) -> dict:
        if self.handle.get('endpoint') and time.monotonic() - self._status_checked > 15 and not self._status_lock.locked():
            async with self._status_lock:
                self._status_checked = time.monotonic()
                try:
                    matched = next((a for a in await self._assignments() if a.get('endpoint') == self.handle['endpoint']), None)
                    if not matched:
                        if self._mark_disconnected('Colab LLM 运行时已回收或释放'):
                            await self._event('disconnected', 'Colab LLM 运行时已回收或释放')
                    else:
                        self._proxy(matched)
                        if self.handle.get('state') in {'ready', 'disconnected', 'error'} and not self.kernel_lock.locked() and self._active_requests == 0 and time.monotonic() - self._health_checked > 30:
                            self._health_checked = time.monotonic()
                            try:
                                _port = self._upstream_port()
                                code = (
                                    "import requests,json,subprocess\n"
                                    "_ok=False;_models=[]\n"
                                    "try:\n"
                                    f" _r=requests.get('http://127.0.0.1:{_port}/health',timeout=4)\n"
                                    " _ok=(_r.status_code==200)\n"
                                    " if _ok:\n"
                                    f"  _mr=requests.get('http://127.0.0.1:{_port}/v1/models',timeout=4)\n"
                                    "  if _mr.status_code==200: _models=[m.get('id') for m in (_mr.json().get('data') or []) if m.get('id')]\n"
                                    "except Exception: pass\n"
                                    "print('LLM_HEALTH:'+json.dumps({'ok':_ok,'models':_models,'memory':subprocess.getoutput('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits')}))"
                                )
                                result = await self._run_health_probe_code(code)
                                line = next((x[len('LLM_HEALTH:'):] for x in result['stdout'].splitlines() if x.startswith('LLM_HEALTH:')), None)
                                health = json.loads(line) if line and not result.get('executionError') else {}
                                if health.get('ok'):
                                    self._health_failures = 0
                                alias = self.handle.get('model_alias') or self._config.get('model_alias')
                                bin_label = 'ninfer-serve' if (self.handle.get('engine') or self._config.get('engine')) == 'ninfer' else 'llama-server'
                                patch = {
                                    'state': 'ready' if health.get('ok') else 'error',
                                    'error': None if health.get('ok') else f'{bin_label} 不可用，可尝试重启服务',
                                    'message': f'大模型 {alias} 已就绪（OpenAI API 可用）' if health.get('ok') else f'{bin_label} 不可用，可尝试重启服务',
                                    'disconnected_at': None,
                                }
                                if health.get('models'):
                                    patch['loaded_models'] = health['models']
                                if health.get('ok') and (self.handle.get('state') != 'ready' or not self.handle.get('ready_at')):
                                    recovered_at = float(self.handle.get('ready_at') or self.touch_activity(persist=False))
                                    patch['ready_at'] = recovered_at
                                    patch['last_activity'] = max(float(self.handle.get('last_activity') or 0.0), recovered_at)
                                    self.last_activity = patch['last_activity']
                                try:
                                    used, total = health['memory'].splitlines()[0].split(',')
                                    patch.update(memory_used=int(used.strip()) * 1024**2, memory_total=int(total.strip()) * 1024**2)
                                except (KeyError, ValueError, IndexError):
                                    pass
                                self._save(**patch)
                                if health.get('ok') and 'execute' not in self.__dict__ and len(self._proxy_idle) < 2:
                                    self._schedule_prewarm()
                            except AdapterError as exc:
                                self._health_failures += 1
                                log.warning('LLM Jupyter health check failed (%d): %s', self._health_failures, exc)
                                if self.handle.get('state') == 'ready' and self._health_failures < 3:
                                    self._health_checked = time.monotonic() - 20
                                else:
                                    if self._mark_disconnected('LLM Jupyter 控制通道不可达'):
                                        await self._event('disconnected', 'LLM Jupyter 控制通道不可达')
                except AdapterError as exc:
                    if self._mark_disconnected(str(exc)):
                        await self._event('disconnected', str(exc))

        aid = self._effective_account_id()
        same_quota_account = self._quota is not None and (self._quota.get('account_id') in (None, aid))
        if self.oauth.path_for(aid).is_file() and (not same_quota_account or time.monotonic() - self._quota_checked > 60) and not self._quota_lock.locked():
            try:
                await asyncio.wait_for(self.quota(), timeout=8)
            except Exception:
                pass

        h = self.handle
        result = self._public()
        end_ts = float(h['disconnected_at']) if h.get('state') == 'disconnected' and h.get('disconnected_at') else time.time()
        uptime = max(0, end_ts - float(h.get('started_at') or end_ts)) if h.get('endpoint') else 0
        result['uptime'] = uptime
        result['last_activity'] = self.last_activity
        quota = dict(self._quota) if (self._quota and self._quota.get('account_id') in (None, aid)) else None
        result['quota'] = quota
        result['session_start_balance'] = h.get('session_start_balance')

        if self.cu_ledger is not None:
            scope_cu = self.cu_ledger.scope_metrics(self.scope)
            ledger_summary = self.cu_ledger.summary(account_id=aid)
            result['cu_scope'] = self.scope
            result['cu_breakdown'] = ledger_summary['scopes']
            result['total_cu_used'] = scope_cu.get('total_cu_used')
            result['rate_hourly'] = scope_cu.get('rate_hourly')
            result['shared_account'] = scope_cu.get('shared_account')
            if scope_cu.get('active') and h.get('endpoint'):
                result['session_cu_actual'] = scope_cu.get('session_cu_actual')
                result['session_cu_estimated'] = scope_cu.get('session_cu_estimated')
                result['session_cu_used'] = scope_cu.get('session_cu_used')
            else:
                result['session_cu_actual'] = None
                result['session_cu_estimated'] = None
                result['session_cu_used'] = None
        else:
            result['session_cu_actual'] = None
            result['session_cu_estimated'] = None
            result['session_cu_used'] = None
        return result

    async def read_server_logs(self, lines: int = 120) -> str:
        if not self.handle.get('endpoint'):
            return ''
        n = max(1, int(lines or 120))
        prefer_ninfer = str(self.handle.get('engine') or (self._config or {}).get('engine') or '').strip().lower() == 'ninfer'
        tail_code = (
            "import json\n"
            "from pathlib import Path\n"
            "_root=Path('/content/DrawingStudioLLM')\n"
            "_cands=[_root/'ninfer-serve.log', _root/'llama-server.log']\n"
            "if not " + repr(prefer_ninfer) + ":\n"
            " _cands=[_root/'llama-server.log', _root/'ninfer-serve.log']\n"
            "_sf=_root/'process.json'\n"
            "if _sf.is_file():\n"
            " try:\n"
            "  _eng=str(json.loads(_sf.read_text(encoding='utf-8')).get('engine') or '')\n"
            "  if _eng=='ninfer': _cands=[_root/'ninfer-serve.log', _root/'llama-server.log']\n"
            "  elif _eng: _cands=[_root/'llama-server.log', _root/'ninfer-serve.log']\n"
            " except Exception: pass\n"
            "_ex=[p for p in _cands if p.is_file()]\n"
            "_p=_ex[0] if _ex else _cands[0]\n"
            "print('\\n'.join(_p.read_text(encoding='utf-8',errors='replace').splitlines()[-" + str(n) + ":]) if _p.is_file() else '')\n"
        )
        # Prefer reusing an open idle keep-alive proxy slot when available to avoid cold WS handshakes.
        if self.handle.get('state') == 'ready' and self.handle.get('proxy_url') and self.handle.get('proxy_token'):
            url = self.handle['proxy_url']
            token = self.handle['proxy_token']
            slot = None
            async with self._proxy_pool_lock:
                for idx in range(len(self._proxy_idle) - 1, -1, -1):
                    cand = self._proxy_idle[idx]
                    if isinstance(cand, dict) and _ws_is_open(cand.get('ws')) and cand.get('url') == url:
                        slot = self._proxy_idle.pop(idx)
                        slot['token'] = token
                        break
            if slot is not None:
                healthy = False
                try:
                    res = await self._run_proxy_cell_slot(slot, url, token, tail_code, timeout=45.0)
                    healthy = res.get('executionError') is None
                    return res.get('stdout', '')
                except Exception:
                    healthy = False
                finally:
                    await asyncio.shield(self._release_proxy_slot(slot, healthy=healthy, url=url, token=token))
        res = await self.execute(tail_code, timeout=45, activity=False, interrupt_on_timeout=False)
        return res.get('stdout', '')

    async def execute(self, code: str, timeout=120, *, activity=True, interrupt_on_timeout=True, on_line=None):
        async with self.kernel_lock:
            if activity:
                self.touch_activity(persist=False)
            url, token = await self._connection()
            params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
            headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
            kernel = self._control_kernel_id
            sent = False
            try:
                async def _discover_kernel(current_kernel):
                    async with httpx.AsyncClient(timeout=30) as client:
                        if current_kernel:
                            r = await client.get(url + '/api/kernels/' + quote(current_kernel, safe=''), params=params, headers=headers)
                            if r.status_code == 404:
                                current_kernel = None
                            elif r.status_code != 200:
                                raise AdapterError(f'内核查询失败（HTTP {r.status_code}）')
                        if not current_kernel:
                            r = await client.get(url + '/api/kernels', params=params, headers=headers)
                            if r.status_code != 200:
                                raise AdapterError(f'内核列表失败（HTTP {r.status_code}）')
                            kernels = [k for k in r.json() if k.get('id') not in self._proxy_all]
                            if kernels:
                                current_kernel = kernels[0]['id']
                            else:
                                r = await client.post(url + '/api/kernels', json={'name': 'python3'}, params=params, headers=headers)
                                if r.status_code not in (200, 201):
                                    raise AdapterError(f'创建内核失败（HTTP {r.status_code}）')
                                current_kernel = r.json()['id']
                            self._control_kernel_id = current_kernel
                            self._save(kernel_id=current_kernel)
                    return current_kernel

                now_m = time.monotonic()
                used_cached = bool(kernel and (now_m - self._kernel_verified_at) < 60.0)
                if not used_cached:
                    kernel = await _discover_kernel(kernel)

                session, msgid = uuid.uuid4().hex, uuid.uuid4().hex
                message = {
                    'header': {
                        'msg_id': msgid, 'session': session, 'username': 'drawing-studio-llm',
                        'date': datetime.now(timezone.utc).isoformat(), 'msg_type': 'execute_request', 'version': '5.3',
                    },
                    'parent_header': {}, 'metadata': {}, 'channel': 'shell',
                    'content': {
                        'code': code, 'silent': False, 'store_history': False, 'user_expressions': {},
                        'allow_stdin': False, 'stop_on_error': True,
                    },
                }

                def _ws_url(kid):
                    return url.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1) + '/api/kernels/' + quote(kid, safe='') + '/channels?' + urlencode({**params, 'session_id': session})

                stdout, stderr, error, reply, idle = [], [], None, False, False
                line_buf = ''

                async def _run_ws(kid):
                    nonlocal error, reply, idle, sent, line_buf
                    async with connect(_ws_url(kid), additional_headers=headers, open_timeout=30, max_size=None) as ws:
                        self._control_kernel_id = kid
                        self._kernel_verified_at = time.monotonic()
                        sent = True
                        await ws.send(_pack(message))
                        async for raw in ws:
                            m = _unpack(raw)
                            if (m.get('parent_header') or {}).get('msg_id') != msgid:
                                continue
                            kind, c = (m.get('header') or {}).get('msg_type'), m.get('content') or {}
                            if kind == 'stream':
                                text = c.get('text', '')
                                if c.get('name') == 'stderr':
                                    stderr.append(text)
                                else:
                                    stdout.append(text)
                                    if on_line is not None and text:
                                        line_buf += text
                                        while '\n' in line_buf:
                                            ln, line_buf = line_buf.split('\n', 1)
                                            res_cb = on_line(ln.rstrip('\r'))
                                            if inspect.isawaitable(res_cb):
                                                await res_cb
                            elif kind in ('execute_result', 'display_data'):
                                stdout.append(str(c.get('data', {}).get('text/plain', '')) + '\n')
                            elif kind == 'error':
                                error = {'name': c.get('ename'), 'value': c.get('evalue')}
                            elif kind == 'execute_reply':
                                reply = True
                                if c.get('status') == 'error':
                                    error = {'name': c.get('ename'), 'value': c.get('evalue')}
                                elif c.get('status') not in {'ok'}:
                                    error = {'name': 'ExecutionAborted', 'value': c.get('status')}
                            elif kind == 'status' and c.get('execution_state') == 'idle':
                                idle = True
                            if reply and idle:
                                break

                async with asyncio.timeout(timeout):
                    try:
                        await _run_ws(kernel)
                    except Exception:
                        self._kernel_verified_at = 0.0
                        if sent or not used_cached:
                            raise
                        kernel = await _discover_kernel(None)
                        await _run_ws(kernel)
                if not (reply and idle):
                    self._kernel_verified_at = 0.0
                    raise AdapterError('Jupyter连接提前关闭，执行结果未知')
                return {'stdout': ''.join(stdout), 'stderr': ''.join(stderr), 'executionError': error}
            except (TimeoutError, asyncio.CancelledError) as exc:
                self._kernel_verified_at = 0.0
                if interrupt_on_timeout and kernel:
                    try:
                        async with httpx.AsyncClient(timeout=10) as client:
                            await client.post(url + '/api/kernels/' + quote(kernel, safe='') + '/interrupt', params=params, headers=headers)
                    except httpx.HTTPError:
                        pass
                if isinstance(exc, asyncio.CancelledError):
                    raise
                msg = 'Jupyter执行超时，已请求中断；不会自动重放代码' if interrupt_on_timeout else 'Jupyter控制通道超时，远端结果未知'
                raise AdapterError(msg) from None
            except AdapterError:
                self._kernel_verified_at = 0.0
                raise
            except Exception as exc:
                self._kernel_verified_at = 0.0
                raise AdapterError(f'Jupyter通道失败（{type(exc).__name__}）') from None

    def _read_wg_env(self) -> dict[str, str]:
        path = self._wg_env_path
        if not path or not path.is_file():
            return {}
        parsed: dict[str, str] = {}
        try:
            for raw_line in path.read_text(encoding='utf-8').splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith('#') or '=' not in stripped:
                    continue
                key, val = stripped.split('=', 1)
                clean_val = val.strip()
                if len(clean_val) >= 2 and clean_val[0] == clean_val[-1] and clean_val[0] in {'"', "'"}:
                    clean_val = clean_val[1:-1]
                parsed[key.strip()] = clean_val
        except OSError:
            return {}
        return parsed

    def _direct_wg_peer_ip(self, target_port: int | None = None) -> str | None:
        if target_port is not None and int(target_port) not in DIRECT_WG_ALLOWED_PORTS:
            return None
        if not self.handle.get('endpoint') or self.handle.get('state') != 'ready':
            return None
        if time.monotonic() < self._direct_wg_cooldown_until:
            return None
        wg_env = self._read_wg_env()
        peer_ip = wg_env.get('COLAB_WG_PEER_IP') or ''
        if not peer_ip and wg_env.get('COLAB_WG_ADDRESS'):
            peer_ip = wg_env['COLAB_WG_ADDRESS'].split('/', 1)[0].strip()
        return peer_ip or None

    def _get_direct_http_client(self) -> httpx.AsyncClient:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if (
            self._direct_http_client is None
            or getattr(self._direct_http_client, 'is_closed', False)
            or (loop is not None and self._direct_http_loop is not loop)
        ):
            self._direct_http_client = httpx.AsyncClient(
                trust_env=False,
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=60.0),
            )
            self._direct_http_loop = loop
        return self._direct_http_client

    def _get_proxy_http_client(self) -> httpx.AsyncClient:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if (
            self._proxy_http_client is None
            or getattr(self._proxy_http_client, 'is_closed', False)
            or (loop is not None and self._proxy_http_loop is not loop)
        ):
            self._proxy_http_client = httpx.AsyncClient(timeout=20.0)
            self._proxy_http_loop = loop
        return self._proxy_http_client

    async def _close_slot_ws(self, slot):
        if not isinstance(slot, dict):
            return
        ws_cm = slot.pop('ws_cm', None)
        ws = slot.pop('ws', None)
        try:
            if ws_cm is not None and hasattr(ws_cm, '__aexit__'):
                await asyncio.wait_for(ws_cm.__aexit__(None, None, None), timeout=3.0)
            elif ws is not None and hasattr(ws, 'close'):
                await asyncio.wait_for(ws.close(), timeout=3.0)
        except Exception:
            pass

    def _schedule_close_proxy_pool(self):
        prewarm = self._prewarm_task
        self._prewarm_task = None
        if prewarm and not prewarm.done():
            prewarm.cancel()
        idle = list(self._proxy_idle)
        remote_kids = [
            kid for kid in self._proxy_all
            if kid and kid != self._control_kernel_id
        ]
        url = self.handle.get('proxy_url')
        token = self.handle.get('proxy_token')
        self._proxy_idle.clear()
        self._proxy_all.clear()
        client = self._proxy_http_client
        self._proxy_http_client = None
        self._proxy_http_loop = None
        direct_client = self._direct_http_client
        self._direct_http_client = None
        self._direct_http_loop = None
        self._direct_wg_cooldown_until = 0.0
        if idle or client is not None or direct_client is not None or (remote_kids and url and token):
            try:
                loop = asyncio.get_running_loop()
                async def _cleanup():
                    for s in idle:
                        await self._close_slot_ws(s)
                    if direct_client is not None and not getattr(direct_client, 'is_closed', False):
                        try:
                            await direct_client.aclose()
                        except Exception:
                            pass
                    if remote_kids and isinstance(url, str) and url.startswith(('http://', 'https://')) and token:
                        del_client = client if (client is not None and not getattr(client, 'is_closed', False) and hasattr(client, 'delete')) else None
                        own_del_client = del_client is None
                        if own_del_client:
                            del_client = httpx.AsyncClient(timeout=5.0)
                        params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
                        headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
                        try:
                            for kid in remote_kids:
                                try:
                                    await del_client.delete(
                                        url + '/api/kernels/' + quote(str(kid), safe=''),
                                        params=params,
                                        headers=headers,
                                        timeout=5.0,
                                    )
                                except Exception:
                                    pass
                        finally:
                            if own_del_client:
                                try:
                                    await del_client.aclose()
                                except Exception:
                                    pass
                    if client is not None and not getattr(client, 'is_closed', False):
                        try:
                            await client.aclose()
                        except Exception:
                            pass
                loop.create_task(_cleanup())
            except RuntimeError:
                pass

    async def _close_proxy_pool(self, *, delete_remote: bool = False):
        prewarm = self._prewarm_task
        self._prewarm_task = None
        if prewarm and not prewarm.done():
            prewarm.cancel()
            await asyncio.gather(prewarm, return_exceptions=True)
        async with self._proxy_pool_lock:
            idle = list(self._proxy_idle)
            remote_kids = [
                kid for kid in self._proxy_all
                if kid and kid != self._control_kernel_id
            ]
            self._proxy_idle.clear()
            self._proxy_all.clear()
        for s in idle:
            await self._close_slot_ws(s)
        client = self._proxy_http_client
        self._proxy_http_client = None
        self._proxy_http_loop = None
        direct_client = self._direct_http_client
        self._direct_http_client = None
        self._direct_http_loop = None
        self._direct_wg_cooldown_until = 0.0
        if direct_client is not None and not getattr(direct_client, 'is_closed', False):
            try:
                await direct_client.aclose()
            except Exception:
                pass
        if delete_remote and remote_kids:
            url = self.handle.get('proxy_url')
            token = self.handle.get('proxy_token')
            if url and token:
                del_client = client if (client is not None and not getattr(client, 'is_closed', False)) else None
                own_del_client = del_client is None
                if own_del_client:
                    del_client = httpx.AsyncClient(timeout=5.0)
                params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
                headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
                try:
                    for kid in remote_kids:
                        try:
                            await del_client.delete(
                                url + '/api/kernels/' + quote(str(kid), safe=''),
                                params=params,
                                headers=headers,
                                timeout=5.0,
                            )
                        except Exception:
                            pass
                finally:
                    if own_del_client:
                        try:
                            await del_client.aclose()
                        except Exception:
                            pass
        if client is not None and not getattr(client, 'is_closed', False):
            try:
                await client.aclose()
            except Exception:
                pass

    def _schedule_prewarm(self, target_count: int | None = None):
        if self.handle.get('state') != 'ready' or not self.handle.get('endpoint'):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        cfg_parallel = int((self._config or {}).get('parallel') or 1)
        default_goal = max(2, cfg_parallel)
        goal = min(MAX_PROXY_KERNELS, max(1, int(target_count if target_count is not None else default_goal)))

        async def _worker():
            try:
                for step in range(goal):
                    if self.handle.get('state') != 'ready' or not self.handle.get('endpoint'):
                        return
                    async with self._proxy_pool_lock:
                        cur_count = len(self._proxy_idle)
                    if cur_count >= goal:
                        return
                    if step > 0:
                        await asyncio.sleep(0.3)
                    url = self.handle.get('proxy_url')
                    token = self.handle.get('proxy_token')
                    if not (url and token and self.handle.get('proxy_expires_at', 0) > time.time() + 120):
                        url, token = await self._connection()
                    slot = await self._acquire_proxy_slot(url, token)
                    healthy = False
                    try:
                        await self._ensure_slot_ws(slot, url, token)
                        healthy = True
                    finally:
                        await asyncio.shield(self._release_proxy_slot(slot, healthy=healthy, url=url, token=token, allow_prewarm=False))
            except (Exception, asyncio.CancelledError):
                return

        self._prewarm_task = loop.create_task(_worker())

    async def _acquire_proxy_slot(self, url: str, token: str) -> dict:
        if '_acquire_proxy_kernel' in self.__dict__:
            kid = await self._acquire_proxy_kernel(url, token)
            return {'kid': kid, 'ws': None, 'ws_cm': None, 'session': uuid.uuid4().hex, 'url': url, 'token': token, 'verified_at': 0.0}

        params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
        headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
        client = self._get_proxy_http_client()

        while True:
            async with self._proxy_pool_lock:
                cand = self._proxy_idle.pop() if self._proxy_idle else None
            if cand is None:
                break
            slot = (
                cand
                if isinstance(cand, dict)
                else {'kid': str(cand), 'ws': None, 'ws_cm': None, 'session': uuid.uuid4().hex, 'url': url, 'token': token, 'verified_at': 0.0}
            )
            kid = slot['kid']
            same_url = slot.get('url') == url
            same_conn = same_url and slot.get('token') == token
            if same_url and _ws_is_open(slot.get('ws')):
                slot['token'] = token
                return slot
            if same_conn and (time.monotonic() - float(slot.get('verified_at') or 0.0)) < PROXY_KERNEL_VERIFIED_TTL:
                return slot
            if not same_conn:
                await self._close_slot_ws(slot)
                slot['url'] = url
                slot['token'] = token
            try:
                r = await client.get(url + '/api/kernels/' + quote(kid, safe=''), params=params, headers=headers, timeout=15.0)
                if r.status_code == 200:
                    slot['verified_at'] = time.monotonic()
                    return slot
            except httpx.HTTPError:
                pass
            await self._close_slot_ws(slot)
            async with self._proxy_pool_lock:
                self._proxy_all.discard(kid)

        r = await client.post(url + '/api/kernels', json={'name': 'python3'}, params=params, headers=headers, timeout=20.0)
        if r.status_code not in (200, 201):
            raise AdapterError(f'创建代理内核失败（HTTP {r.status_code}）')
        kid = r.json()['id']
        async with self._proxy_pool_lock:
            self._proxy_all.add(kid)
        return {'kid': kid, 'ws': None, 'ws_cm': None, 'session': uuid.uuid4().hex, 'url': url, 'token': token, 'verified_at': time.monotonic()}

    async def _ensure_slot_ws(self, slot: dict, url: str, token: str):
        ws = slot.get('ws')
        if _ws_is_open(ws) and slot.get('url') == url:
            slot['token'] = token
            return ws
        await self._close_slot_ws(slot)
        params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
        ws_headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
        if not slot.get('session'):
            slot['session'] = uuid.uuid4().hex
        ws_url = (
            url.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1)
            + '/api/kernels/' + quote(slot['kid'], safe='')
            + '/channels?' + urlencode({**params, 'session_id': slot['session']})
        )
        cm = connect(
            ws_url,
            additional_headers=ws_headers,
            open_timeout=30,
            ping_interval=15,
            ping_timeout=8,
            max_size=None,
        )
        ws = await cm.__aenter__()
        slot['ws_cm'] = cm
        slot['ws'] = ws
        slot['url'] = url
        slot['token'] = token
        slot['verified_at'] = time.monotonic()
        return ws

    async def _release_proxy_slot(self, slot: dict, *, healthy: bool, url: str, token: str, allow_prewarm: bool = True):
        kid = _slot_kid(slot)
        if '_release_proxy_kernel' in self.__dict__:
            if not healthy and isinstance(slot, dict):
                await self._close_slot_ws(slot)
            await self._release_proxy_kernel(kid, healthy=healthy, url=url, token=token)
            if allow_prewarm and not healthy and self.handle.get('state') == 'ready' and not self._proxy_idle:
                self._schedule_prewarm(1)
            return

        if not healthy:
            if isinstance(slot, dict):
                await self._close_slot_ws(slot)
            params = {'colab-runtime-proxy-token': token, 'authuser': '0'}
            headers = {'X-Colab-Client-Agent': 'colab-cli', 'X-Colab-Runtime-Proxy-Token': token}
            client = self._get_proxy_http_client()
            try:
                await client.post(url + '/api/kernels/' + quote(kid, safe='') + '/interrupt', params=params, headers=headers, timeout=8.0)
            except Exception:
                pass
            try:
                await client.delete(url + '/api/kernels/' + quote(kid, safe=''), params=params, headers=headers, timeout=8.0)
            except Exception:
                pass
            async with self._proxy_pool_lock:
                self._proxy_all.discard(kid)
                min_goal = min(MAX_PROXY_KERNELS, max(2, int((self._config or {}).get('parallel') or 1)))
                need_replenish = len(self._proxy_idle) < min_goal
            if allow_prewarm and need_replenish and self.handle.get('state') == 'ready':
                self._schedule_prewarm()
            return

        if isinstance(slot, dict) and slot.get('ws') is not None and not _ws_is_open(slot.get('ws')):
            await self._close_slot_ws(slot)
        slot['verified_at'] = time.monotonic()
        returned = False
        async with self._proxy_pool_lock:
            if len(self._proxy_idle) < MAX_PROXY_KERNELS:
                self._proxy_idle.append(slot)
                returned = True
            else:
                self._proxy_all.discard(kid)
        if not returned and isinstance(slot, dict):
            await self._close_slot_ws(slot)

    async def _acquire_proxy_kernel(self, url: str, token: str) -> str:
        slot = await self._acquire_proxy_slot(url, token)
        return slot['kid']

    async def _release_proxy_kernel(self, kid: str, *, healthy: bool, url: str, token: str):
        await self._release_proxy_slot({'kid': kid, 'ws': None, 'ws_cm': None}, healthy=healthy, url=url, token=token)

    async def _run_proxy_cell_slot(self, slot: dict, url: str, token: str, code: str, *, timeout: float) -> dict:
        session = slot.get('session') or uuid.uuid4().hex
        slot['session'] = session
        msgid = uuid.uuid4().hex
        message = {
            'header': {
                'msg_id': msgid, 'session': session, 'username': 'drawing-studio-llm-proxy',
                'date': datetime.now(timezone.utc).isoformat(), 'msg_type': 'execute_request', 'version': '5.3',
            },
            'parent_header': {}, 'metadata': {}, 'channel': 'shell',
            'content': {'code': code, 'silent': False, 'store_history': False, 'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True},
        }
        stdout, stderr, error, reply, idle = [], [], None, False, False
        async with asyncio.timeout(timeout):
            ws = await self._ensure_slot_ws(slot, url, token)
            await ws.send(_pack(message))
            async for raw in ws:
                m = _unpack(raw)
                if (m.get('parent_header') or {}).get('msg_id') != msgid:
                    continue
                kind, c = (m.get('header') or {}).get('msg_type'), m.get('content') or {}
                if kind == 'stream':
                    (stderr if c.get('name') == 'stderr' else stdout).append(c.get('text', ''))
                elif kind in ('execute_result', 'display_data'):
                    stdout.append(str(c.get('data', {}).get('text/plain', '')) + '\n')
                elif kind == 'error':
                    error = {'name': c.get('ename'), 'value': c.get('evalue')}
                elif kind == 'execute_reply':
                    reply = True
                    if c.get('status') == 'error':
                        error = {'name': c.get('ename'), 'value': c.get('evalue')}
                    elif c.get('status') not in {'ok'}:
                        error = {'name': 'ExecutionAborted', 'value': c.get('status')}
                elif kind == 'status' and c.get('execution_state') == 'idle':
                    idle = True
                if reply and idle:
                    break
        if not (reply and idle):
            raise AdapterError('LLM 代理 WebSocket 连接提前关闭')
        return {'stdout': ''.join(stdout), 'stderr': ''.join(stderr), 'executionError': error}

    async def _run_proxy_cell(self, kid: str, url: str, token: str, code: str, *, timeout: float) -> dict:
        slot = {'kid': kid, 'ws': None, 'ws_cm': None, 'session': uuid.uuid4().hex, 'url': url, 'token': token, 'verified_at': 0.0}
        try:
            return await self._run_proxy_cell_slot(slot, url, token, code, timeout=timeout)
        finally:
            await self._close_slot_ws(slot)

    async def _cleanup_remote_payload(self, slot: dict, url: str, token: str, remote_path: str | None) -> None:
        if not remote_path or not isinstance(slot, dict):
            return
        cleanup_code = (
            'import os as _os\n'
            'try:\n'
            f'    _os.unlink({remote_path!r})\n'
            'except OSError:\n'
            '    pass\n'
        )
        try:
            await self._run_proxy_cell_slot(slot, url, token, cleanup_code, timeout=15.0)
        except Exception:
            pass

    async def _prepare_proxy_code(
        self,
        slot: dict,
        url: str,
        token: str,
        raw_payload: bytes,
        use_zlib: bool,
        template: str,
    ) -> tuple[str, str | None]:
        if len(raw_payload) <= REMOTE_PAYLOAD_THRESHOLD_BYTES:
            encoded = base64.b64encode(raw_payload).decode('ascii')
            code = (
                f'PAYLOAD = {encoded!r}\n'
                f'PAYLOAD_ZLIB = {use_zlib!r}\n'
                'PAYLOAD_PATH = None\n'
                + template
            )
            return code, None

        remote_path = f'/tmp/ds_llm_payload_{uuid.uuid4().hex}.bin'
        chunk_size = max(1, int(REMOTE_PAYLOAD_CHUNK_BYTES))
        wrote_any = False
        try:
            for offset in range(0, len(raw_payload), chunk_size):
                part_b64 = base64.b64encode(raw_payload[offset:offset + chunk_size]).decode('ascii')
                mode = 'wb' if offset == 0 else 'ab'
                write_code = (
                    'import base64 as _b64\n'
                    f'with open({remote_path!r}, {mode!r}) as _pf:\n'
                    f'    _pf.write(_b64.b64decode({part_b64!r}))\n'
                )
                chunk_res = await self._run_proxy_cell_slot(slot, url, token, write_code, timeout=30.0)
                wrote_any = True
                if chunk_res.get('executionError'):
                    err = chunk_res['executionError']
                    raise AdapterError(f"LLM 分片写入失败：{err.get('value') or err.get('name')}")
        except Exception:
            if wrote_any:
                await self._cleanup_remote_payload(slot, url, token, remote_path)
            raise

        code = (
            'PAYLOAD = None\n'
            f'PAYLOAD_ZLIB = {use_zlib!r}\n'
            f'PAYLOAD_PATH = {remote_path!r}\n'
            + template
        )
        return code, remote_path

    def _upstream_port(self) -> int:
        raw = self.handle.get('port')
        try:
            port = int(raw)
        except (TypeError, ValueError):
            return 18080
        return port if 1 <= port <= 65535 else 18080

    async def proxy_http(self, method: str, path: str, *, payload: dict | None = None, query: dict | None = None, headers: dict | None = None, timeout: float = 300.0, port: int | None = None) -> tuple[int, dict, bytes]:
        if not await self.ensure_ready():
            raise AdapterError('大模型服务未就绪，请先在「大模型」页启动 GPU')
        self.touch_activity()
        self._active_requests += 1
        self._request_count += 1
        try:
            target_port = int(port) if port is not None else self._upstream_port()
            direct_ip = self._direct_wg_peer_ip(target_port)
            if direct_ip:
                direct_url = f'http://{direct_ip}:{target_port}/' + str(path or '').lstrip('/')
                try:
                    d_client = self._get_direct_http_client()
                    d_resp = await d_client.request(
                        str(method or 'GET').upper(),
                        direct_url,
                        params=query,
                        json=payload,
                        headers=headers or {},
                        timeout=httpx.Timeout(float(timeout), connect=DIRECT_WG_CONNECT_TIMEOUT),
                    )
                    resp_headers = {
                        k: v for k, v in d_resp.headers.items()
                        if k.lower() in ('content-type', 'cache-control')
                    }
                    self.touch_activity()
                    return d_resp.status_code, resp_headers, d_resp.content
                except httpx.HTTPError as exc:
                    self._direct_wg_cooldown_until = time.monotonic() + DIRECT_WG_COOLDOWN_SECONDS
                    log.info('Direct WG %s:%d unavailable (%s); falling back to Jupyter WS pool', direct_ip, target_port, exc)

            url, token = await self._connection()
            spec = {
                'method': str(method or 'GET').upper(),
                'path': path,
                'port': target_port,
                'params': query,
                'json': payload,
                'headers': headers or {},
                'timeout': float(timeout),
            }
            raw_payload, use_zlib = _encode_proxy_payload(spec)
            async with self._proxy_sem:
                res = None
                for attempt in range(2):
                    slot = await self._acquire_proxy_slot(url, token)
                    healthy = False
                    sent = False
                    remote_path = None
                    try:
                        code, remote_path = await self._prepare_proxy_code(
                            slot, url, token, raw_payload, use_zlib, HTTP_PROXY_CODE,
                        )
                        session = slot.get('session') or uuid.uuid4().hex
                        slot['session'] = session
                        msgid = uuid.uuid4().hex
                        message = {
                            'header': {
                                'msg_id': msgid, 'session': session, 'username': 'drawing-studio-llm-proxy',
                                'date': datetime.now(timezone.utc).isoformat(), 'msg_type': 'execute_request', 'version': '5.3',
                            },
                            'parent_header': {}, 'metadata': {}, 'channel': 'shell',
                            'content': {'code': code, 'silent': False, 'store_history': False, 'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True},
                        }
                        stdout, stderr, error, reply, idle = [], [], None, False, False
                        async with asyncio.timeout(timeout + 20.0):
                            ws = await self._ensure_slot_ws(slot, url, token)
                            await ws.send(_pack(message))
                            sent = True
                            async for raw in ws:
                                m = _unpack(raw)
                                if (m.get('parent_header') or {}).get('msg_id') != msgid:
                                    continue
                                kind, c = (m.get('header') or {}).get('msg_type'), m.get('content') or {}
                                if kind == 'stream':
                                    (stderr if c.get('name') == 'stderr' else stdout).append(c.get('text', ''))
                                elif kind in ('execute_result', 'display_data'):
                                    stdout.append(str(c.get('data', {}).get('text/plain', '')) + '\n')
                                elif kind == 'error':
                                    error = {'name': c.get('ename'), 'value': c.get('evalue')}
                                elif kind == 'execute_reply':
                                    reply = True
                                    if c.get('status') == 'error':
                                        error = {'name': c.get('ename'), 'value': c.get('evalue')}
                                    elif c.get('status') not in {'ok'}:
                                        error = {'name': 'ExecutionAborted', 'value': c.get('status')}
                                elif kind == 'status' and c.get('execution_state') == 'idle':
                                    idle = True
                                if reply and idle:
                                    break
                        if not (reply and idle):
                            raise AdapterError('LLM 代理 WebSocket 连接提前关闭')
                        res = {'stdout': ''.join(stdout), 'stderr': ''.join(stderr), 'executionError': error}
                        healthy = error is None
                        break
                    except asyncio.CancelledError:
                        if remote_path and not sent:
                            await asyncio.shield(self._cleanup_remote_payload(slot, url, token, remote_path))
                        raise
                    except Exception:
                        if remote_path and not sent:
                            await asyncio.shield(self._cleanup_remote_payload(slot, url, token, remote_path))
                        if sent or attempt == 1:
                            raise
                        await asyncio.shield(self._release_proxy_slot(slot, healthy=False, url=url, token=token, allow_prewarm=False))
                        slot = None
                        continue
                    finally:
                        if slot is not None:
                            await asyncio.shield(self._release_proxy_slot(slot, healthy=healthy, url=url, token=token, allow_prewarm=sent))
            if res.get('executionError'):
                err = res['executionError']
                raise AdapterError(f"LLM 请求代理错误：{err.get('value') or err.get('name')}")
            line = next((ln for ln in res['stdout'].splitlines() if ln.startswith('LLM_HTTP:')), None)
            if not line:
                raise AdapterError('LLM 代理未返回有效响应')
            parsed = json.loads(line[len('LLM_HTTP:'):])
            self.touch_activity()
            return int(parsed.get('status') or 502), dict(parsed.get('headers') or {}), base64.b64decode(parsed.get('body') or '')
        finally:
            self._active_requests = max(0, self._active_requests - 1)

    async def open_stream(self, method: str, path: str, *, payload: dict | None = None, headers: dict | None = None, timeout: float = 600.0):
        """Start streaming an OpenAI request via keep-alive proxy WS; returns (status, content_type, _StreamBody)."""
        if not await self.ensure_ready():
            raise AdapterError('大模型服务未就绪，请先在「大模型」页启动 GPU')

        target_port = self._upstream_port()
        direct_ip = self._direct_wg_peer_ip(target_port)
        if direct_ip:
            direct_url = f'http://{direct_ip}:{target_port}/' + str(path or '').lstrip('/')
            d_resp = None
            try:
                d_client = self._get_direct_http_client()
                d_req = d_client.build_request(
                    str(method or 'POST').upper(),
                    direct_url,
                    json=payload,
                    headers=headers or {},
                    timeout=httpx.Timeout(float(timeout), connect=DIRECT_WG_CONNECT_TIMEOUT),
                )
                d_resp = await d_client.send(d_req, stream=True)
                content_type = d_resp.headers.get('content-type', 'text/event-stream; charset=utf-8')
                self.touch_activity()
                self._active_requests += 1
                self._request_count += 1
                chunk_queue: asyncio.Queue = asyncio.Queue(maxsize=STREAM_QUEUE_MAXSIZE)

                async def _direct_pump():
                    try:
                        async for chunk in d_resp.aiter_raw():
                            if chunk:
                                self.touch_activity()
                                await chunk_queue.put(chunk)
                    finally:
                        self._active_requests = max(0, self._active_requests - 1)
                        self.touch_activity()
                        try:
                            await d_resp.aclose()
                        except Exception:
                            pass
                        try:
                            chunk_queue.put_nowait(None)
                        except asyncio.QueueFull:
                            try:
                                chunk_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                pass
                            try:
                                chunk_queue.put_nowait(None)
                            except BaseException:
                                pass

                direct_task = asyncio.create_task(_direct_pump())
                return d_resp.status_code, content_type, _StreamBody(chunk_queue, direct_task, content_type=content_type)
            except httpx.HTTPError as exc:
                if d_resp is not None:
                    try:
                        await d_resp.aclose()
                    except Exception:
                        pass
                self._direct_wg_cooldown_until = time.monotonic() + DIRECT_WG_COOLDOWN_SECONDS
                log.info('Direct WG stream %s:%d unavailable (%s); falling back to Jupyter WS pool', direct_ip, target_port, exc)

        url, token = await self._connection()
        spec = {
            'method': str(method or 'POST').upper(),
            'path': path,
            'port': target_port,
            'json': payload,
            'headers': headers or {},
            'timeout': float(timeout),
        }
        raw_payload, use_zlib = _encode_proxy_payload(spec)

        await self._proxy_sem.acquire()
        sem_released = False
        try:
            slot = await self._acquire_proxy_slot(url, token)
        except Exception:
            sem_released = True
            self._proxy_sem.release()
            raise

        self.touch_activity()
        self._active_requests += 1
        self._request_count += 1

        chunk_queue: asyncio.Queue = asyncio.Queue(maxsize=STREAM_QUEUE_MAXSIZE)
        loop = asyncio.get_running_loop()
        head_future = loop.create_future()

        async def _pump():
            nonlocal sem_released, slot
            healthy = False
            sent_any = False
            try:
                for attempt in range(2):
                    if slot is None:
                        slot = await self._acquire_proxy_slot(url, token)
                    buf = ''
                    reply = False
                    idle = False
                    sent = False
                    remote_path = None
                    try:
                        code, remote_path = await self._prepare_proxy_code(
                            slot, url, token, raw_payload, use_zlib, STREAM_PROXY_CODE,
                        )
                        session = slot.get('session') or uuid.uuid4().hex
                        slot['session'] = session
                        msgid = uuid.uuid4().hex
                        message = {
                            'header': {
                                'msg_id': msgid, 'session': session, 'username': 'drawing-studio-llm-stream',
                                'date': datetime.now(timezone.utc).isoformat(), 'msg_type': 'execute_request', 'version': '5.3',
                            },
                            'parent_header': {}, 'metadata': {}, 'channel': 'shell',
                            'content': {'code': code, 'silent': False, 'store_history': False, 'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True},
                        }
                        async with asyncio.timeout(timeout + 30.0):
                            ws = await self._ensure_slot_ws(slot, url, token)
                            await ws.send(_pack(message))
                            sent = True
                            sent_any = True
                            async for raw in ws:
                                m = _unpack(raw)
                                if (m.get('parent_header') or {}).get('msg_id') != msgid:
                                    continue
                                kind, c = (m.get('header') or {}).get('msg_type'), m.get('content') or {}
                                if kind == 'stream' and c.get('name') != 'stderr':
                                    buf += c.get('text', '')
                                    while '\n' in buf:
                                        ln, buf = buf.split('\n', 1)
                                        ln = ln.rstrip('\r')
                                        if ln.startswith('LLM_HEAD:'):
                                            info = json.loads(ln[len('LLM_HEAD:'):])
                                            if not head_future.done():
                                                head_future.set_result((int(info.get('status') or 200), str(info.get('content_type') or 'text/event-stream; charset=utf-8')))
                                        elif ln.startswith('LLM_DATA:'):
                                            self.touch_activity()
                                            await chunk_queue.put(base64.b64decode(ln[len('LLM_DATA:'):]))
                                        elif ln == 'LLM_END':
                                            healthy = True
                                elif kind == 'error':
                                    err_msg = f"{c.get('ename', 'Error')}: {c.get('evalue', '')}".strip(': ')
                                    if not head_future.done():
                                        head_future.set_exception(AdapterError(err_msg or 'LLM 流式请求异常'))
                                elif kind == 'execute_reply':
                                    reply = True
                                    if c.get('status') == 'error' and not head_future.done():
                                        head_future.set_exception(AdapterError(c.get('evalue') or 'LLM 流式执行失败'))
                                    elif c.get('status') == 'ok':
                                        healthy = True
                                elif kind == 'status' and c.get('execution_state') == 'idle':
                                    idle = True
                                if reply and idle:
                                    break
                        if not (reply and idle):
                            healthy = False
                        break
                    except asyncio.CancelledError:
                        if remote_path and not sent:
                            await asyncio.shield(self._cleanup_remote_payload(slot, url, token, remote_path))
                        raise
                    except Exception:
                        if remote_path and not sent:
                            await asyncio.shield(self._cleanup_remote_payload(slot, url, token, remote_path))
                        if sent or attempt == 1:
                            raise
                        bad_slot = slot
                        slot = None
                        try:
                            await asyncio.shield(self._release_proxy_slot(bad_slot, healthy=False, url=url, token=token, allow_prewarm=False))
                        except BaseException:
                            pass
                        continue
                if not head_future.done():
                    head_future.set_exception(AdapterError('LLM 流式响应未返回头信息'))
            except BaseException as exc:
                if not head_future.done():
                    head_future.set_exception(exc)
            finally:
                self._active_requests = max(0, self._active_requests - 1)
                self.touch_activity()
                rel_slot = slot
                slot = None
                if rel_slot is not None:
                    try:
                        await asyncio.shield(self._release_proxy_slot(rel_slot, healthy=healthy, url=url, token=token, allow_prewarm=sent_any))
                    except BaseException:
                        pass
                if not sem_released:
                    sem_released = True
                    self._proxy_sem.release()
                try:
                    chunk_queue.put_nowait(None)
                except asyncio.QueueFull:
                    try:
                        chunk_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                    try:
                        chunk_queue.put_nowait(None)
                    except BaseException:
                        pass
                except BaseException:
                    pass

        pump_task = asyncio.create_task(_pump())
        try:
            status_code, content_type = await head_future
        except BaseException:
            if not pump_task.done():
                pump_task.cancel()
            await asyncio.gather(pump_task, return_exceptions=True)
            raise

        return status_code, content_type, _StreamBody(chunk_queue, pump_task, content_type=content_type)
