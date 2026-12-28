"""Unit tests for H3 INT8 dual-worker concurrency, CrispVAE auto-routing, and Comfy frontend static cache."""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from starlette.requests import Request

from .comfy import Comfy, _StaticAssetCache
from .comfy_static_cache import FrontendBundleCache
from .database import Database
from .tasks import Tasks
from .workflows import WorkflowStore, MODEL_LOADERS


def _build_tar_gz(entries: dict[str, bytes], *, symlink_entry: tuple[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        for rel_name, payload in entries.items():
            tar_item = tarfile.TarInfo(name=rel_name)
            tar_item.size = len(payload)
            archive.addfile(tar_item, io.BytesIO(payload))
        if symlink_entry is not None:
            link_item = tarfile.TarInfo(name=symlink_entry[0])
            link_item.type = tarfile.SYMTYPE
            link_item.linkname = symlink_entry[1]
            archive.addfile(link_item)
    return buf.getvalue()


class FrontendStaticBundleCacheTests(unittest.IsolatedAsyncioTestCase):
    def test_archive_extract_lookup_bypass_pruning_and_security(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / 'comfy_static_cache'
            bundle_cache = FrontendBundleCache(cache_dir, retain_versions=2)
            self.assertIsNone(bundle_cache.active_version)

            tar_v1 = _build_tar_gz({
                'assets/app-1111.js': b'console.log("v1");',
                'assets/style.css': b'body{color:red}',
                'index.html': b'<html>raw</html>',
                'api/extensions': b'["bad"]',
                'extensions/core/a.js': b'ext',
            })
            count = bundle_cache.install_archive('1.62.4', tar_v1)
            self.assertEqual(count, 2)
            self.assertEqual(bundle_cache.active_version, '1.62.4')

            js_hit = bundle_cache.lookup('assets/app-1111.js')
            self.assertIsNotNone(js_hit)
            self.assertEqual(js_hit['body'], b'console.log("v1");')
            self.assertIn('javascript', js_hit['headers']['Content-Type'])
            self.assertIn('immutable', js_hit['headers']['Cache-Control'])
            self.assertTrue(js_hit['headers']['ETag'].startswith('"ds-fe-1.62.4-'))

            # Bypass index.html, api/*, extensions/*, traversal, and .ready marker
            for blocked in ('', 'index.html', 'api/extensions', 'extensions/core/a.js', '../active_version.txt', '.ready'):
                self.assertIsNone(bundle_cache.lookup(blocked), f'Expected bypass for {blocked!r}')

            # Install v2 and v3 -> retains only 2 newest versions (v2 + v3), prunes v1
            bundle_cache.install_archive('1.62.5', _build_tar_gz({'assets/app-2222.js': b'v2'}))
            bundle_cache.install_archive('1.62.6', _build_tar_gz({'assets/app-3333.js': b'v3'}))
            self.assertEqual(bundle_cache.active_version, '1.62.6')
            self.assertFalse((cache_dir / '1.62.4').exists())
            self.assertTrue((cache_dir / '1.62.5').exists())
            self.assertTrue((cache_dir / '1.62.6').exists())

            # Reload from disk recovers active version cleanly
            reloaded = FrontendBundleCache(cache_dir, retain_versions=2)
            self.assertEqual(reloaded.active_version, '1.62.6')
            self.assertEqual(reloaded.lookup('assets/app-3333.js')['body'], b'v3')

            # Path traversal and symlinks must be rejected cleanly without corrupting active state
            bad_traversal = _build_tar_gz({'../escape.js': b'evil'})
            with self.assertRaises(ValueError):
                bundle_cache.install_archive('9.9.9', bad_traversal)
            bad_symlink = _build_tar_gz({'assets/ok.js': b'ok'}, symlink_entry=('assets/evil.js', '/etc/passwd'))
            with self.assertRaises(ValueError):
                bundle_cache.install_archive('9.9.8', bad_symlink)
            self.assertEqual(bundle_cache.active_version, '1.62.6')

    def test_static_asset_cache_classify_subgraphs_templates_and_extensions(self):
        sha = 'a' * 64
        self.assertEqual(_StaticAssetCache.classify(f'api/global_subgraphs/{sha}'), (True, True))
        self.assertEqual(_StaticAssetCache.classify('api/global_subgraphs'), (True, False))
        self.assertEqual(_StaticAssetCache.classify('api/workflow_templates'), (True, False))
        self.assertEqual(_StaticAssetCache.classify('api/workflow_templates/core'), (True, False))
        self.assertEqual(_StaticAssetCache.classify('templates/default.json'), (True, False))
        self.assertEqual(_StaticAssetCache.classify('assets/thumb.webp'), (True, True))
        self.assertEqual(_StaticAssetCache.classify('favicon.png'), (True, False))
        # Must remain uncached
        self.assertEqual(_StaticAssetCache.classify('api/extensions'), (False, False))
        self.assertEqual(_StaticAssetCache.classify('api/global_subgraphs/not-a-sha'), (False, False))
        self.assertEqual(_StaticAssetCache.classify('queue'), (False, False))
        self.assertEqual(_StaticAssetCache.classify('history/123'), (False, False))

    async def test_comfy_proxy_serves_synced_disk_bundle_with_zero_mux_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            class StubRuntime:
                handle = {'endpoint': 'gpu-a100-bench'}

            comfy = Comfy(StubRuntime(), data_dir=Path(tmp))
            archive = _build_tar_gz({'assets/chunk-abc.js': b'export const ok = 1;'})
            fetch_calls = []

            async def fake_ensure_ready():
                return None

            async def fake_fetch_bundle(known_version=None, timeout=90):
                fetch_calls.append(known_version)
                if known_version == '1.62.4':
                    return {'status': 'up_to_date', 'version': '1.62.4', 'archive': b''}
                return {'status': 'ok', 'version': '1.62.4', 'archive': archive}

            async def fail_raw_request(*args, **kwargs):
                raise AssertionError('Mux raw_request must not be called on disk bundle hit')

            comfy.mux.ensure_ready = fake_ensure_ready
            comfy.mux.fetch_frontend_bundle = fake_fetch_bundle
            comfy.raw_request = fail_raw_request

            sync1 = await comfy.sync_frontend_bundle()
            self.assertEqual(sync1, {'status': 'ok', 'version': '1.62.4'})
            sync2 = await comfy.sync_frontend_bundle()
            self.assertEqual(sync2, {'status': 'up_to_date', 'version': '1.62.4'})
            self.assertEqual(fetch_calls, [None, '1.62.4'])

            async def empty_receive():
                return {'type': 'http.request', 'body': b'', 'more_body': False}

            req = Request({'type': 'http', 'method': 'GET', 'path': '/comfy/assets/chunk-abc.js', 'query_string': b'', 'headers': []}, empty_receive)
            resp = await comfy.proxy('assets/chunk-abc.js', req)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.body, b'export const ok = 1;')
            etag = resp.headers['etag']

            req304 = Request({
                'type': 'http', 'method': 'GET', 'path': '/comfy/assets/chunk-abc.js', 'query_string': b'',
                'headers': [(b'if-none-match', etag.encode())],
            }, empty_receive)
            resp304 = await comfy.proxy('assets/chunk-abc.js', req304)
            self.assertEqual(resp304.status_code, 304)
            self.assertEqual(resp304.body, b'')

    async def test_kernel_frontend_bundle_multichunk_roundtrip_and_up_to_date(self):
        from .test_comfy_mux import _FakeComfyServer, _FakeKernelHarness, _FakeRuntime
        comfy_sim = _FakeComfyServer()
        comfy_sim.server.start()
        jupyter = _FakeKernelHarness(comfy_sim.server.port)
        jupyter.server.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pkg_dir = Path(tmp) / 'fake_pkg'
                static_dir = pkg_dir / 'static'
                assets_dir = static_dir / 'assets'
                assets_dir.mkdir(parents=True, exist_ok=True)
                (pkg_dir / '__init__.py').write_text('__version__ = "9.8.7"\n', encoding='utf-8')
                (static_dir / 'index.html').write_text('<html>skip-me</html>', encoding='utf-8')
                # > 2.5 MiB incompressible payload forces multi-chunk bundle_resp + bundle_resp_chunk streaming.
                big_wasm = os.urandom(2_600_000)
                (assets_dir / 'engine-1234.wasm').write_bytes(big_wasm)
                (assets_dir / 'entry-abcd.js').write_bytes(b'console.log("from-bundle");')

                fake_pkg = types.ModuleType('comfyui_frontend_package')
                fake_pkg.__file__ = str(pkg_dir / '__init__.py')
                fake_pkg.__version__ = '9.8.7'

                data_dir = Path(tmp) / 'studio_data'
                runtime = _FakeRuntime(jupyter.server.port)
                comfy = Comfy(runtime, data_dir=data_dir)
                try:
                    sys.modules['comfyui_frontend_package'] = fake_pkg
                    try:
                        sync1 = await comfy.sync_frontend_bundle()
                        self.assertEqual(sync1, {'status': 'ok', 'version': '9.8.7'})
                        self.assertTrue(any(m.get('op') == 'bundle_resp_chunk' for m, _ in jupyter.wire_frames))
                        self.assertIsNone(comfy.bundle_cache.lookup('index.html'))

                        sync2 = await comfy.sync_frontend_bundle()
                        self.assertEqual(sync2, {'status': 'up_to_date', 'version': '9.8.7'})
                    finally:
                        sys.modules.pop('comfyui_frontend_package', None)

                    async def empty_receive():
                        return {'type': 'http.request', 'body': b'', 'more_body': False}

                    req = Request({'type': 'http', 'method': 'GET', 'path': '/comfy/assets/engine-1234.wasm', 'query_string': b'', 'headers': []}, empty_receive)
                    resp = await comfy.proxy('assets/engine-1234.wasm', req)
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.body, big_wasm)
                    self.assertEqual(comfy_sim.hits.get('/assets/engine-1234.wasm', 0), 0)
                finally:
                    await comfy.close(delete_remote=False)
        finally:
            jupyter.server.stop()
            comfy_sim.server.stop()


class CrispVaeAutoRewriteTests(unittest.TestCase):
    def test_crispvae_registered_and_auto_rewritten_both_directions(self):
        self.assertEqual(MODEL_LOADERS.get('MiniMaxH3CrispVAELoader'), {'vae_name': 'vae'})
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowStore(Path(tmp))
            wf_path = Path(__file__).resolve().parent.parent / 'workflows' / 'h3-fl2va-keyframes-hq20-int8.json'
            store.save(json.loads(wf_path.read_text('utf-8')))

            # Selecting a CrispVAE file in stock VAELoader workflow auto-upgrades to MiniMaxH3CrispVAELoader
            crisp_built = store.build({
                'workflow_id': 'h3-fl2va-keyframes-hq20-int8',
                'video_vae': 'minimax_h3_crispvae_enc_int8_convrot.safetensors',
            })
            self.assertEqual(crisp_built['prompt']['13']['class_type'], 'MiniMaxH3CrispVAELoader')
            self.assertEqual(crisp_built['prompt']['13']['inputs']['vae_name'], 'minimax_h3_crispvae_enc_int8_convrot.safetensors')
            self.assertEqual(crisp_built['prompt']['14']['class_type'], 'VAELoader')
            self.assertTrue(any(m['comfy_name'] == 'minimax_h3_crispvae_enc_int8_convrot.safetensors' for m in crisp_built['required_models']))

            # Switching a MiniMaxH3CrispVAELoader workflow back to a non-crisp VAE auto-downgrades to VAELoader
            custom_rec = json.loads(wf_path.read_text('utf-8'))
            custom_rec['id'] = 'h3-custom-crisp-test'
            custom_rec['workflow']['13']['class_type'] = 'MiniMaxH3CrispVAELoader'
            custom_rec['workflow']['13']['inputs']['vae_name'] = 'minimax_h3_crispvae_enc_int8_convrot.safetensors'
            store.save(custom_rec)

            reverted = store.build({
                'workflow_id': 'h3-custom-crisp-test',
                'video_vae': 'minimax_h3_video_vae_dully_seamless_v1_int8convrot.safetensors',
            })
            self.assertEqual(reverted['prompt']['13']['class_type'], 'VAELoader')


class HighVramDualVideoConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _video_row(unet_name: str, *, unet_size: int | None = None, free_gpu: bool = False, seedvr2: bool = False) -> dict:
        prompt = {'10': {'class_type': 'UNETLoader', 'inputs': {'unet_name': unet_name}}}
        if seedvr2:
            prompt['30'] = {'class_type': 'SeedVR2VideoUpscaler', 'inputs': {}}
        req_models = [{'kind': 'diffusion_models', 'comfy_name': unet_name, **({'size': unet_size} if unet_size else {})}]
        return {
            'id': f'row-{unet_name}',
            'media_kind': 'video',
            'params': {'free_gpu_before_run': free_gpu},
            'prompt': prompt,
            'required_models': req_models,
        }

    def test_heavy_task_matrix_across_vram_and_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = Database(root / 'studio.sqlite3')
            store = WorkflowStore(root)

            class HandleRuntime:
                def __init__(self, handle):
                    self.handle = handle

            int8_row = self._video_row('minimax_h3_fl2va_pruned_int8_convrot.safetensors', unet_size=21 * 1024**3)
            bf16_row = self._video_row('minimax_h3_fl2va_bf16.safetensors', unet_size=39 * 1024**3)
            misnamed_huge = self._video_row('minimax_h3_int8_fake.safetensors', unet_size=39 * 1024**3)
            seedvr2_row = self._video_row('minimax_h3_fl2va_pruned_int8_convrot.safetensors', seedvr2=True)
            free_row = self._video_row('minimax_h3_fl2va_pruned_int8_convrot.safetensors', free_gpu=True)

            # A100 80G (by memory_total) -> INT8 concurrent, BF16/SeedVR2/free/huge exclusive
            t80 = Tasks(db, HandleRuntime({'actual_gpu': 'NVIDIA A100-SXM4-80GB', 'memory_total': 85899345920}), None, None, store, lambda *a: None)
            self.assertFalse(t80._is_heavy_task(int8_row))
            self.assertTrue(t80._is_heavy_task(bf16_row))
            self.assertTrue(t80._is_heavy_task(misnamed_huge))
            self.assertTrue(t80._is_heavy_task(seedvr2_row))
            self.assertTrue(t80._is_heavy_task(free_row))

            # G4 96G (by gpu label) -> INT8 concurrent
            t96 = Tasks(db, HandleRuntime({'gpu': 'G4'}), None, None, store, lambda *a: None)
            self.assertFalse(t96._is_heavy_task(int8_row))
            self.assertTrue(t96._is_heavy_task(bf16_row))

            # A100 40G and L4 24G -> INT8 remains exclusive
            t40 = Tasks(db, HandleRuntime({'actual_gpu': 'NVIDIA A100-SXM4-40GB', 'memory_total': 42949672960}), None, None, store, lambda *a: None)
            self.assertTrue(t40._is_heavy_task(int8_row))
            t24 = Tasks(db, HandleRuntime({'gpu': 'L4', 'memory_total': 24 * 1024**3}), None, None, store, lambda *a: None)
            self.assertTrue(t24._is_heavy_task(int8_row))

    async def test_two_int8_videos_run_concurrently_on_80gb_while_bf16_serializes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'comfy_workers': 2})
            store = WorkflowStore(root)

            class DualRuntime:
                handle = {'state': 'ready', 'actual_gpu': 'NVIDIA A100-SXM4-80GB', 'memory_total': 85899345920}

            class DualComfy:
                async def active_ports(self, ports=(8188, 8189)):
                    return [8188, 8189]
                async def request(self, method, path, port=8188, **kwargs):
                    return {}

            tasks_engine = Tasks(db, DualRuntime(), DualComfy(), None, store, lambda *a: None, poll_interval=0.01)
            running_now = 0
            peak_parallel = 0
            ports_used = []
            both_started = asyncio.Event()

            async def fake_execute(row, port=8188):
                nonlocal running_now, peak_parallel
                running_now += 1
                peak_parallel = max(peak_parallel, running_now)
                ports_used.append(port)
                if running_now >= 2:
                    both_started.set()
                await asyncio.sleep(0.08)
                running_now -= 1
                db.save('tasks', {**row, 'status': 'completed', 'stage': 'completed'})

            tasks_engine._execute = fake_execute
            await tasks_engine.start()
            try:
                for idx in range(2):
                    r = self._video_row('minimax_h3_fl2va_pruned_int8_convrot.safetensors')
                    r.update(id=f'int8-{idx}', status='queued', created_at=f'2026-12-28T00:00:0{idx}Z')
                    db.save('tasks', r)
                    await tasks_engine._enqueue(r['id'])
                await asyncio.wait_for(both_started.wait(), timeout=2.0)
                await asyncio.sleep(0.15)
                self.assertEqual(peak_parallel, 2)
                self.assertEqual(set(ports_used), {8188, 8189})

                # Now queue two BF16 videos -> must serialize on port 8188 (peak == 1)
                peak_parallel = 0
                ports_used.clear()
                for idx in range(2):
                    r = self._video_row('minimax_h3_fl2va_bf16.safetensors')
                    r.update(id=f'bf16-{idx}', status='queued', created_at=f'2026-12-28T00:01:0{idx}Z')
                    db.save('tasks', r)
                    await tasks_engine._enqueue(r['id'])
                deadline = asyncio.get_running_loop().time() + 2.0
                while asyncio.get_running_loop().time() < deadline:
                    if all(db.get('tasks', f'bf16-{i}')['status'] == 'completed' for i in range(2)):
                        break
                    await asyncio.sleep(0.02)
                self.assertEqual(peak_parallel, 1)
                self.assertEqual(ports_used, [8188, 8188])
            finally:
                await tasks_engine.stop()

    async def test_patch_settings_comfy_workers_2_hot_launches_extra_worker(self):
        from . import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'mode': 'persistent', 'comfy_workers': 1})
            store = WorkflowStore(root)
            launched = []
            done_ev = asyncio.Event()

            class StubOAuth:
                path = root / 'missing-colab.json'
                def list_accounts(self):
                    return []

            class ReadyRuntime:
                handle = {'state': 'ready', 'endpoint': 'gpu-a100-live'}
                oauth = StubOAuth()
                async def ensure_extra_workers(self, workers=2):
                    launched.append(workers)
                    done_ev.set()
                    return [8188, 8189]

            class StubComfy:
                async def active_ports(self, ports=(8188, 8189)):
                    return [8188, 8189]

            t = Tasks(db, ReadyRuntime(), StubComfy(), None, store, lambda *a: None)
            with patch.multiple(main, db=db, runtime=t.runtime, tasks=t), patch.object(main.auth, 'check', return_value='test'):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                    resp = await client.patch('/api/settings', json={'comfy_workers': 2})
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.json()['comfy_workers'], 2)
                await asyncio.wait_for(done_ev.wait(), timeout=2.0)
                self.assertEqual(launched, [2])


if __name__ == '__main__':
    unittest.main()
