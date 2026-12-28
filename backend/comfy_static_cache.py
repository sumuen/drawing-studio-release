"""Persistent local disk cache for ComfyUI's versioned frontend static bundle."""
from __future__ import annotations

import io
import logging
import mimetypes
import os
import re
import secrets
import shutil
import tarfile
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)

# Kernel-side helper embedded into COMFY_MUX_KERNEL_CODE to stream comfyui_frontend_package/static once per release.
FRONTEND_BUNDLE_KERNEL_CODE = '''
def _pack_frontend_bundle(rid, known_version):
    spool = None
    try:
        pkg = _importlib.import_module('comfyui_frontend_package')
        try: ver = _impmeta.version('comfyui-frontend-package')
        except Exception: ver = str(getattr(pkg, '__version__', 'unknown'))
        static_dir = _os.path.join(_os.path.dirname(_os.path.abspath(pkg.__file__)), 'static')
        if not _os.path.isdir(static_dir): raise FileNotFoundError('static dir missing')
        if known_version and str(known_version) == str(ver):
            _send({'op': 'bundle_resp', 'id': rid, 'status': 'up_to_date', 'version': ver, 'eof': True}); return
        spool = _tempfile.SpooledTemporaryFile(max_size=24 * 1024 * 1024)
        with _tarfile.open(fileobj=spool, mode='w:gz', compresslevel=1) as tf:
            for dirpath, _, filenames in _os.walk(static_dir):
                for fn in filenames:
                    full = _os.path.join(dirpath, fn)
                    rel = _os.path.relpath(full, static_dir).replace(_os.sep, '/')
                    if rel == 'index.html' or _os.path.islink(full) or not _os.path.isfile(full): continue
                    tf.add(full, arcname=rel, recursive=False)
        total_len = spool.tell(); spool.seek(0)
        sent_first = False
        while True:
            chunk = spool.read(_MUX_CHUNK)
            if not chunk: break
            eof = spool.tell() >= total_len
            if not sent_first:
                _send({'op': 'bundle_resp', 'id': rid, 'status': 'ok', 'version': ver, 'eof': eof}, (chunk,))
                sent_first = True
            else:
                _send({'op': 'bundle_resp_chunk', 'id': rid, 'eof': eof}, (chunk,))
        if not sent_first:
            _send({'op': 'bundle_resp', 'id': rid, 'status': 'ok', 'version': ver, 'eof': True})
    except Exception as exc:
        _send({'op': 'bundle_err', 'id': rid, 'error': f'{type(exc).__name__}: {exc}'})
    finally:
        _mux_close_quietly(spool)
'''

_VERSION_TAG_RE = re.compile(r'^[A-Za-z0-9._-]{1,64}$')
_MAX_ARCHIVE_FILES = 5000
_MAX_ARCHIVE_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_BYPASS_PREFIXES = ('api/', 'extensions/', 'userdata/', 'templates/')
_BYPASS_EXACT = frozenset({'', 'index.html'})
_MEDIA_TYPE_OVERRIDES = {
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.wasm': 'application/wasm',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
    '.ttf': 'font/ttf',
    '.eot': 'application/vnd.ms-fontobject',
    '.ico': 'image/x-icon',
    '.webp': 'image/webp',
    '.avif': 'image/avif',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.map': 'application/json',
    '.txt': 'text/plain; charset=utf-8',
}


def _sanitize_version_tag(version_tag: str) -> str:
    cleaned = str(version_tag or '').strip()
    if not _VERSION_TAG_RE.fullmatch(cleaned) or cleaned in {'.', '..'}:
        raise ValueError(f'Invalid frontend version tag: {version_tag!r}')
    return cleaned


def _media_type_for_path(file_path: Path) -> str:
    override = _MEDIA_TYPE_OVERRIDES.get(file_path.suffix.lower())
    if override:
        return override
    guessed, _ = mimetypes.guess_type(file_path.name)
    return guessed or 'application/octet-stream'


def _safe_relative_parts(raw_path: str) -> tuple[str, ...] | None:
    if not raw_path or '\\' in raw_path or '\x00' in raw_path or raw_path.startswith('/'):
        return None
    posix_path = PurePosixPath(raw_path)
    if posix_path.is_absolute():
        return None
    parts = posix_path.parts
    if not parts or any(part in {'', '.', '..'} for part in parts):
        return None
    return parts


class FrontendBundleCache:
    """Version-keyed local static asset store synced once per frontend release over mux."""

    def __init__(self, cache_root: Path, *, retain_versions: int = 2):
        self.cache_root = Path(cache_root)
        self.retain_versions = max(1, int(retain_versions))
        self._active_file = self.cache_root / 'active_version.txt'
        self._cached_version: str | None = None
        self._cached_root_resolved: Path | None = None
        self._load_active_from_disk()

    def _load_active_from_disk(self) -> None:
        try:
            stored = self._active_file.read_text(encoding='utf-8').strip()
            version_tag = _sanitize_version_tag(stored)
        except (OSError, ValueError):
            self._cached_version = None
            self._cached_root_resolved = None
            return
        version_dir = self.cache_root / version_tag
        if (version_dir / '.ready').is_file():
            self._cached_version = version_tag
            self._cached_root_resolved = version_dir.resolve()
        else:
            self._cached_version = None
            self._cached_root_resolved = None

    @property
    def active_version(self) -> str | None:
        if self._cached_version is None:
            self._load_active_from_disk()
        elif self._cached_root_resolved is None or not (self._cached_root_resolved / '.ready').is_file():
            self._load_active_from_disk()
        return self._cached_version

    def _write_active_version(self, version_tag: str) -> None:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_root / f'.active-{secrets.token_hex(4)}.tmp'
        tmp_path.write_text(version_tag + '\n', encoding='utf-8')
        os.replace(tmp_path, self._active_file)
        version_dir = (self.cache_root / version_tag).resolve()
        self._cached_version = version_tag
        self._cached_root_resolved = version_dir

    def _prune_old_versions(self, keep_version: str) -> None:
        if not self.cache_root.is_dir():
            return
        candidates = []
        for child in self.cache_root.iterdir():
            if not child.is_dir() or child.name.startswith('.') or child.name == keep_version:
                continue
            ready_marker = child / '.ready'
            mtime = ready_marker.stat().st_mtime if ready_marker.is_file() else child.stat().st_mtime
            candidates.append((mtime, child))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, stale_dir in candidates[max(0, self.retain_versions - 1):]:
            shutil.rmtree(stale_dir, ignore_errors=True)

    def install_archive(self, version_tag: str, archive_bytes: bytes) -> int:
        """Atomically extract a gzipped tar archive of frontend static files for version_tag."""
        cleaned_ver = _sanitize_version_tag(version_tag)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        target_dir = self.cache_root / cleaned_ver
        if (target_dir / '.ready').is_file():
            self._write_active_version(cleaned_ver)
            self._prune_old_versions(cleaned_ver)
            return 0

        staging_dir = self.cache_root / f'.staging-{cleaned_ver}-{secrets.token_hex(4)}'
        staging_dir.mkdir(parents=True, exist_ok=True)
        staging_resolved = staging_dir.resolve()
        extracted_count = 0
        extracted_bytes = 0
        try:
            with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r:gz') as archive:
                for member in archive.getmembers():
                    raw_name = member.name
                    while raw_name.startswith('./'):
                        raw_name = raw_name[2:]
                    if not raw_name or raw_name == '.':
                        continue
                    parts = _safe_relative_parts(raw_name)
                    if parts is None:
                        raise ValueError(f'Unsafe archive member path: {member.name!r}')
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise ValueError(f'Non-regular archive member rejected: {member.name!r}')
                    rel_posix = '/'.join(parts)
                    if rel_posix in _BYPASS_EXACT or rel_posix.startswith(_BYPASS_PREFIXES):
                        continue
                    extracted_count += 1
                    extracted_bytes += int(member.size)
                    if extracted_count > _MAX_ARCHIVE_FILES or extracted_bytes > _MAX_ARCHIVE_UNCOMPRESSED_BYTES:
                        raise ValueError('Frontend static bundle exceeds safety limits')
                    dest_path = (staging_dir.joinpath(*parts)).resolve()
                    if not dest_path.is_relative_to(staging_resolved):
                        raise ValueError(f'Archive path escapes staging dir: {member.name!r}')
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    src_stream = archive.extractfile(member)
                    if src_stream is None:
                        continue
                    with src_stream, dest_path.open('wb') as dst_stream:
                        shutil.copyfileobj(src_stream, dst_stream, length=262144)
            (staging_dir / '.ready').write_text(f'{cleaned_ver}\n', encoding='utf-8')
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            os.replace(staging_dir, target_dir)
            self._write_active_version(cleaned_ver)
            self._prune_old_versions(cleaned_ver)
            return extracted_count
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def lookup(self, norm_path: str) -> dict | None:
        """Serve a pre-synced static frontend asset directly from local NVMe disk."""
        version_tag = self.active_version
        root_resolved = self._cached_root_resolved
        if not version_tag or root_resolved is None:
            return None
        cleaned = str(norm_path or '').lstrip('/')
        if cleaned in _BYPASS_EXACT or cleaned.startswith(_BYPASS_PREFIXES):
            return None
        parts = _safe_relative_parts(cleaned)
        if parts is None or parts[-1] == '.ready':
            return None
        candidate = (root_resolved.joinpath(*parts)).resolve()
        if not candidate.is_relative_to(root_resolved) or not candidate.is_file():
            return None
        try:
            stat_entry = candidate.stat()
            body = candidate.read_bytes()
        except OSError:
            return None
        cache_control = 'public, max-age=31536000, immutable' if cleaned.startswith('assets/') else 'no-cache'
        etag = f'"ds-fe-{version_tag}-{stat_entry.st_size}-{stat_entry.st_mtime_ns}"'
        return {
            'body': body,
            'headers': {
                'Content-Type': _media_type_for_path(candidate),
                'ETag': etag,
                'Cache-Control': cache_control,
            },
        }
