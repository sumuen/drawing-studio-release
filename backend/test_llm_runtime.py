"""Offline unit tests for CuLedger split accounting, LlmRuntime isolation, OpenAI proxy routes, and bootstrapper."""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if 'DRAWING_DATA' not in os.environ:
    os.environ['DRAWING_DATA'] = tempfile.mkdtemp(prefix='drawing-test-llm-')

from . import main
from .cu_accounting import CuLedger
from .llm_runtime import LlmRuntime, normalize_llm_config
from .runtime import Runtime, TunnelRequestError
import colab.llm_bootstrap as llm_bootstrap
from colab.llm_bootstrap import build_server_argv, validate_hf_repo_id, validate_safe_relpath


def _write_colab_cred(path: Path, name: str = 'colab.json') -> Path:
    target = path / name
    target.write_text(json.dumps({
        'client_id': 'cid-test',
        'client_secret': 'sec-test',
        'refresh_token': '1//ref-test',
        'access_token': 'ya29.tok-test',
        'expires_at': 9999999999,
    }))
    return target


class CuAccountingTests(unittest.TestCase):
    def test_single_and_dual_runtime_split_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / 'cu_ledger.json'
            ledger = CuLedger(ledger_path)

            # 1) Start image alone on G4 at t=1000, balance=3500
            ledger.start_session('image', account_id='account4', gpu='G4', endpoint='ep-img', started_at=1000.0, start_balance=3500.0)
            # Observed alone for 1800s (0.5h) at 12.0 CU/h -> drops 6.0 CU
            ledger.record_sample(
                'account4',
                balance=3494.0,
                consumption_rate=12.0,
                assignments_count=1,
                active_runtimes=[{'scope': 'image', 'account_id': 'account4', 'gpu': 'G4', 'endpoint': 'ep-img', 'active': True}],
                now=2800.0,
            )
            img_m = ledger.scope_metrics('image', now=2800.0)
            self.assertAlmostEqual(img_m['session_cu_used'], 6.0, places=3)
            self.assertEqual(img_m['rate_hourly'], 12.0)

            # 2) Start llm on L4 concurrently on same account4 at t=2800
            ledger.start_session('llm', account_id='account4', gpu='L4', model='qwen3.8-27b-uncensored', endpoint='ep-llm', started_at=2800.0, start_balance=3494.0)
            # Both run together for 3600s (1.0h); total rate=16.80 CU/h (infers L4 = 4.80), balance drops by 16.80
            ledger.record_sample(
                'account4',
                balance=3477.2,
                consumption_rate=16.8,
                assignments_count=2,
                active_runtimes=[
                    {'scope': 'image', 'account_id': 'account4', 'gpu': 'G4', 'endpoint': 'ep-img', 'active': True},
                    {'scope': 'llm', 'account_id': 'account4', 'gpu': 'L4', 'model': 'qwen3.8-27b-uncensored', 'endpoint': 'ep-llm', 'active': True},
                ],
                now=6400.0,
            )
            img_after = ledger.scope_metrics('image', now=6400.0)
            llm_after = ledger.scope_metrics('llm', now=6400.0)
            self.assertTrue(img_after['shared_account'])
            self.assertTrue(llm_after['shared_account'])
            # image burned 6.0 (alone) + 12.0 (concurrent) = 18.0
            self.assertAlmostEqual(img_after['session_cu_used'], 18.0, places=2)
            # llm burned 4.80 (concurrent)
            self.assertAlmostEqual(llm_after['session_cu_used'], 4.8, places=2)
            self.assertAlmostEqual(llm_after['rate_hourly'], 4.8, places=2)

            # 3) End llm session and check persistence reload
            rec = ledger.end_session('llm', reason='manual', ended_at=6400.0)
            self.assertAlmostEqual(rec['cu_used'], 4.8, places=2)

            reloaded = CuLedger(ledger_path)
            self.assertAlmostEqual(reloaded.scope_metrics('llm', now=6400.0)['total_cu_used'], 4.8, places=2)
            self.assertAlmostEqual(reloaded.scope_metrics('image', now=6400.0)['session_cu_used'], 18.0, places=2)

            # 4) reset_totals resets completed history without harming active image session
            reloaded.reset_totals()
            self.assertEqual(reloaded.scope_metrics('llm', now=6400.0)['total_cu_used'], 0.0)
            self.assertTrue(reloaded.scope_metrics('image', now=6400.0)['active'])

    def test_external_session_cap_and_idle_gap_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = CuLedger(Path(tmp) / 'cu_ledger.json')
            # First session closes at balance 3500.0
            ledger.start_session('llm', account_id='account4', gpu='L4', endpoint='ep-1', started_at=100.0, start_balance=3500.0)
            ledger.record_sample('account4', balance=3500.0, consumption_rate=4.8, assignments_count=1, now=100.0)
            ledger.end_session('llm', ended_at=100.0)

            # Days later, external notebook dropped balance to 3400.0 before new session starts
            ledger.start_session('llm', account_id='account4', gpu='L4', endpoint='ep-2', started_at=10000.0, start_balance=3400.0)
            # External notebook ALSO running concurrently (assignments_count=2, only 1 tracked) for 1800s; balance drops 10.0
            ledger.record_sample(
                'account4',
                balance=3390.0,
                consumption_rate=16.0,
                assignments_count=2,
                active_runtimes=[{'scope': 'llm', 'account_id': 'account4', 'gpu': 'L4', 'endpoint': 'ep-2', 'active': True}],
                now=11800.0,
            )
            m = ledger.scope_metrics('llm', now=11800.0)
            # Tracked L4 (learned 4.8 CU/h from ep-1 * 0.5h = 2.40) must NOT absorb external 10.0 CU drop
            self.assertAlmostEqual(m['session_cu_used'], 2.4, places=2)

    def test_cu_ledger_end_session_with_none_measured_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = CuLedger(Path(tmp) / 'cu_ledger.json')
            ledger.start_session('llm', account_id='account4', gpu='L4', model='qwen3.8-27b-uncensored', endpoint=None, started_at=1000.0, start_balance=3500.0)
            rec = ledger.end_session('llm', reason='failed', ended_at=1005.0)
            self.assertIsNotNone(rec)
            self.assertEqual(rec['reason'], 'failed')
            self.assertIsNone(ledger.data['scopes']['llm']['active_session'])
            self.assertFalse(ledger.scope_metrics('llm', now=1005.0)['active'])


class CrossRuntimeProtectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_reset_never_unassigns_sibling_or_baseline_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            ledger = CuLedger(root / 'cu_ledger.json')

            unassigned = []
            img_rt = None
            llm_rt = None

            img_rt = Runtime(
                lambda: {'colab_credentials_file': str(cred), 'mode': 'temporary'},
                cu_ledger=ledger,
                protected_endpoints=lambda: [llm_rt.handle.get('endpoint')] if llm_rt and llm_rt.handle.get('endpoint') else [],
                scope='image',
            )
            img_rt.path = root / 'runtime.json'

            llm_rt = LlmRuntime(
                lambda: {'colab_credentials_file': str(cred), 'mode': 'temporary'},
                cu_ledger=ledger,
                protected_endpoints=lambda: [img_rt.handle.get('endpoint')] if img_rt and img_rt.handle.get('endpoint') else [],
                scope='llm',
                data_dir=root,
            )

            # Suppose external notebook ep-ext + llm ep-llm + image ep-img are all active on Colab
            all_rows = [
                {'endpoint': 'ep-ext', 'runtimeProxyInfo': {'url': 'https://ext', 'token': 't0'}},
                {'endpoint': 'ep-llm', 'runtimeProxyInfo': {'url': 'https://llm', 'token': 't1'}},
                {'endpoint': 'ep-img', 'runtimeProxyInfo': {'url': 'https://img', 'token': 't2'}},
            ]

            async def fake_assignments(account_id=None):
                return list(all_rows)

            async def fake_tun(method, path, params=None, headers=None, account_id=None):
                if path.startswith('/tun/m/unassign/'):
                    ep = path.rsplit('/', 1)[-1]
                    if method == 'GET':
                        return {'token': 'tok-' + ep}
                    unassigned.append(ep)
                    all_rows[:] = [row for row in all_rows if row.get('endpoint') != ep]
                return {}

            img_rt._assignments = fake_assignments
            img_rt._tun = fake_tun
            llm_rt._assignments = fake_assignments
            llm_rt._tun = fake_tun

            img_rt.handle = {'state': 'error', 'endpoint': 'ep-img', 'baseline_endpoints': ['ep-ext']}
            llm_rt.handle = {'state': 'ready', 'endpoint': 'ep-llm', 'baseline_endpoints': ['ep-ext']}

            # Resetting image must only unassign ep-img, leaving ep-llm and ep-ext alone
            await img_rt.reset()
            self.assertEqual(unassigned, ['ep-img'])

            # Now simulate allocation_unknown on image while ep-llm and ep-ext exist
            unassigned.clear()
            img_rt.handle = {'state': 'allocation_unknown', 'baseline_endpoints': ['ep-ext']}
            stopped = await img_rt.stop(trigger='manual')
            self.assertEqual(stopped['state'], 'off')
            self.assertEqual(unassigned, [])

            # And resetting llm must only unassign ep-llm
            img_rt.handle = {'state': 'ready', 'endpoint': 'ep-img'}
            await llm_rt.reset()
            self.assertEqual(unassigned, ['ep-llm'])


class LlmLifecycleAndBootstrapTests(unittest.IsolatedAsyncioTestCase):
    def test_bootstrap_validators_and_argv(self):
        self.assertEqual(validate_hf_repo_id('huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF'), 'huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF')
        with self.assertRaises(ValueError):
            validate_hf_repo_id('../bad/repo')
        with self.assertRaises(ValueError):
            validate_safe_relpath('../secret.gguf')
        with self.assertRaises(ValueError):
            validate_safe_relpath('/abs/path.gguf')

        argv = build_server_argv(
            '/content/DrawingStudioLLM/bin/llama-server',
            '/content/DrawingStudioLLM/models/m.gguf',
            {
                'model_alias': 'qwen3.8-27b-uncensored',
                'ctx_size': 32768,
                'parallel': 2,
                'kv_cache_type': 'q8_0',
                'gpu_layers': 999,
                'enable_thinking': False,
            },
            mmproj_path='/content/DrawingStudioLLM/models/mmproj.gguf',
        )
        self.assertIn('--host', argv)
        self.assertIn('127.0.0.1', argv)
        self.assertIn('--port', argv)
        self.assertIn('18080', argv)
        self.assertIn('--flash-attn', argv)
        self.assertIn('--reasoning-budget', argv)
        self.assertIn('0', argv)
        self.assertIn('--mmproj', argv)

    def test_needs_cudart_detects_missing_cuda_in_libggml_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp)
            binary = bin_dir / 'llama-server'
            cuda_so = bin_dir / 'libggml-cuda.so'
            binary.write_bytes(b'')
            cuda_so.write_bytes(b'')

            class _FakeProc:
                def __init__(self, stdout='', stderr='', returncode=0):
                    self.stdout = stdout
                    self.stderr = stderr
                    self.returncode = returncode

            def fake_run(cmd, **kwargs):
                target = str(cmd[1])
                if target.endswith('llama-server'):
                    return _FakeProc('libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6\n')
                if target.endswith('libggml-cuda.so'):
                    return _FakeProc('\tlibcudart.so.12 => not found\n\tlibcublas.so.12 => not found\n')
                return _FakeProc()

            with patch.object(llm_bootstrap.subprocess, 'run', side_effect=fake_run):
                self.assertTrue(llm_bootstrap._needs_cudart(binary))

    async def test_llm_start_stop_and_idle_watchdog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            ledger = CuLedger(root / 'cu_ledger.json')
            events = []

            llm_rt = LlmRuntime(
                lambda: {'colab_credentials_file': str(cred), 'mode': 'temporary'},
                lambda ev, payload: events.append((ev, dict(payload))),
                cu_ledger=ledger,
                scope='llm',
                data_dir=root,
            )

            released_eps = set()

            async def fake_tun(method, path, params=None, headers=None, account_id=None):
                if path == '/tun/m/ccu-info':
                    return {
                        'currentBalance': 3500.0,
                        'consumptionRateHourly': 4.8,
                        'assignmentsCount': 1 if llm_rt.handle.get('endpoint') and llm_rt.handle.get('endpoint') not in released_eps else 0,
                        'eligibleGpus': ['L4', 'A100', 'G4'],
                    }
                if path == '/tun/m/assignments':
                    ep = llm_rt.handle.get('endpoint')
                    if ep and ep not in released_eps:
                        return [{'endpoint': ep, 'runtimeProxyInfo': {'url': 'https://llm-proxy', 'token': 'ptok'}}]
                    return []
                if path == '/tun/m/assign':
                    if method == 'GET':
                        return {'token': 'assign-tok'}
                    released_eps.discard('ep-llm-1')
                    return {'endpoint': 'ep-llm-1', 'runtimeProxyInfo': {'url': 'https://llm-proxy', 'token': 'ptok'}}
                if path.startswith('/tun/m/unassign/'):
                    ep = path.rsplit('/', 1)[-1]
                    if method == 'GET':
                        return {'token': 'unassign-tok'}
                    released_eps.add(ep)
                    return {}
                return {}

            async def fake_execute(code, timeout=120, *, activity=True, interrupt_on_timeout=True, on_line=None):
                if on_line:
                    for stage in ('LLM_STAGE:binary', 'LLM_STAGE:model', 'LLM_STAGE:starting'):
                        await on_line(stage)
                return {
                    'stdout': 'LLM_READY:' + json.dumps({
                        'ok': True, 'port': 18080, 'gpu': 'NVIDIA L4', 'memory': '19500, 23034',
                        'model_alias': 'qwen3.8-27b-uncensored', 'models': ['qwen3.8-27b-uncensored'],
                    }) + '\n',
                    'stderr': '',
                    'executionError': None,
                }

            llm_rt._tun = fake_tun
            llm_rt.execute = fake_execute

            st = await llm_rt.start({'gpu': 'L4', 'mode': 'temporary', 'idle_minutes': 10})
            self.assertEqual(st['state'], 'ready')
            self.assertEqual(st['gpu'], 'L4')
            self.assertEqual(st['model_alias'], 'qwen3.8-27b-uncensored')
            stage_states = [ev_payload['state'] for _, ev_payload in events]
            self.assertIn('downloading_binary', stage_states)
            self.assertIn('downloading_model', stage_states)
            self.assertIn('starting_llm', stage_states)

            # Check independent llm_idle_watchdog_tick
            with patch.object(main, 'llm_runtime', llm_rt), patch.object(main, 'runtime', None):
                ready_at = llm_rt.handle['ready_at']
                llm_rt._status_checked = 1e12  # avoid live HTTP probe in status()
                self.assertFalse(await main.llm_idle_watchdog_tick(now=ready_at + 120.0))
                llm_rt._active_requests = 1
                self.assertFalse(await main.llm_idle_watchdog_tick(now=ready_at + 700.0))
                llm_rt._active_requests = 0
                self.assertTrue(await main.llm_idle_watchdog_tick(now=ready_at + 700.0))
                self.assertEqual(llm_rt.handle['state'], 'off')
                self.assertEqual(llm_rt.handle['stop_trigger'], 'idle_watchdog')

    async def test_llm_start_503_failure_cleans_allocation_unknown_and_ends_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            ledger = CuLedger(root / 'cu_ledger.json')

            llm_rt = LlmRuntime(
                lambda: {'colab_credentials_file': str(cred), 'mode': 'temporary'},
                lambda ev, payload: None,
                cu_ledger=ledger,
                scope='llm',
                data_dir=root,
            )

            async def fake_tun(method, path, params=None, headers=None, account_id=None):
                if path == '/tun/m/ccu-info':
                    return {
                        'currentBalance': 3500.0,
                        'consumptionRateHourly': 0.0,
                        'assignmentsCount': 0,
                        'eligibleGpus': ['L4'],
                    }
                if path == '/tun/m/assignments':
                    return []
                if path == '/tun/m/assign':
                    if method == 'GET':
                        return {'token': 'assign-tok'}
                    raise TunnelRequestError(
                        'Colab 隧道暂不可用或无空闲算力（HTTP 503）',
                        status_code=503,
                        kind='capacity',
                    )
                return {}

            llm_rt._tun = fake_tun
            with self.assertRaises(TunnelRequestError):
                await llm_rt.start({'gpu': 'L4', 'mode': 'temporary', 'auto_retry': False})

            self.assertEqual(llm_rt.handle['state'], 'error')
            self.assertTrue(llm_rt.handle.get('error'))
            self.assertFalse(ledger.scope_metrics('llm')['active'])


class OpenAiRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_routes_auth_offline_streaming_and_account_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root, 'colab-account4.json')
            db = main.Database(root / 'studio.sqlite3')
            db.save('settings', {
                'id': 'main',
                'password_hash': main.password_hash('pw-test'),
                'active_colab_account': 'account4',
                'colab_accounts': [{'id': 'account4', 'label': '账号4'}],
            })
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('test-llm')['key']
            ledger = CuLedger(root / 'cu_ledger.json')

            rt = Runtime(lambda: db.get('settings', 'main'), cu_ledger=ledger, scope='image')
            rt.path = root / 'runtime.json'
            llm_rt = LlmRuntime(lambda: db.get('settings', 'main'), cu_ledger=ledger, scope='llm', data_dir=root)

            async def fake_proxy_http(method, path, *, payload=None, query=None, headers=None, timeout=300.0):
                if path == '/v1/models':
                    return 200, {'content-type': 'application/json'}, json.dumps({
                        'object': 'list',
                        'data': [{'id': 'qwen3.8-27b-uncensored', 'object': 'model', 'owned_by': 'llama.cpp'}],
                    }).encode()
                return 200, {'content-type': 'application/json'}, json.dumps({
                    'id': 'chatcmpl-1',
                    'object': 'chat.completion',
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '测试回复'}}],
                }).encode()

            async def fake_open_stream(method, path, *, payload=None, headers=None, timeout=600.0):
                async def _gen():
                    yield b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
                    yield b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
                    yield b'data: [DONE]\n\n'
                return 200, 'text/event-stream', _gen()

            llm_rt.proxy_http = fake_proxy_http
            llm_rt.open_stream = fake_open_stream

            with (
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'runtime', rt),
                patch.object(main, 'llm_runtime', llm_rt),
                patch.object(main, 'cu_ledger', ledger),
                patch.object(main, 'oauth_flows', None),
            ):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                    # Unauthenticated rejected
                    r_unauth = await client.post('/api/llm/v1/chat/completions', json={'messages': []})
                    self.assertEqual(r_unauth.status_code, 401)

                    headers = {'Authorization': f'Bearer {api_key}'}
                    # Presets & offline 503
                    r_pre = await client.get('/api/llm/presets', headers=headers)
                    self.assertEqual(r_pre.status_code, 200)
                    self.assertEqual(r_pre.json()['default_config']['gpu'], 'L4')

                    r_off = await client.post('/api/llm/v1/chat/completions', headers=headers, json={'messages': [{'role': 'user', 'content': 'hi'}]})
                    self.assertEqual(r_off.status_code, 503)
                    self.assertEqual(r_off.json()['error']['code'], 'llm_not_ready')

                    # Config update masks hf_token
                    r_cfg = await client.patch('/api/llm/config', headers=headers, json={'hf_token': 'hf_secret_123', 'ctx_size': 16384})
                    self.assertEqual(r_cfg.status_code, 200)
                    self.assertTrue(r_cfg.json()['config']['has_hf_token'])
                    self.assertNotIn('hf_token', r_cfg.json()['config'])

                    # Mark ready and test account deletion guard + models + non-stream + stream
                    llm_rt.handle = {'state': 'ready', 'endpoint': 'ep-llm', 'colab_account': 'account4', 'model_alias': 'qwen3.8-27b-uncensored'}
                    llm_rt._status_checked = 1e12
                    r_del = await client.delete('/api/oauth/colab/accounts/account4', headers=headers)
                    self.assertEqual(r_del.status_code, 409)

                    r_mod = await client.get('/v1/models', headers=headers)
                    self.assertEqual(r_mod.status_code, 200)
                    self.assertIn('qwen3.8-27b-uncensored', [m['id'] for m in r_mod.json()['data']])

                    r_chat = await client.post('/v1/chat/completions', headers=headers, json={'model': 'qwen3.8-27b-uncensored', 'messages': [{'role': 'user', 'content': 'hi'}]})
                    self.assertEqual(r_chat.status_code, 200)
                    self.assertEqual(r_chat.json()['choices'][0]['message']['content'], '测试回复')

                    r_stream = await client.post('/api/llm/v1/chat/completions', headers=headers, json={'model': 'qwen3.8-27b-uncensored', 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True})
                    self.assertEqual(r_stream.status_code, 200)
                    self.assertIn('text/event-stream', r_stream.headers['content-type'])
                    self.assertIn('hello ', r_stream.text)
                    self.assertIn('[DONE]', r_stream.text)

                    r_cu = await client.get('/api/cu/summary', headers=headers)
                    self.assertEqual(r_cu.status_code, 200)
                    self.assertIn('image', r_cu.json()['scopes'])
                    self.assertIn('llm', r_cu.json()['scopes'])


class AsrAndProxyStabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_proxy_preserves_valid_token_and_keeps_warm_ws_across_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            rt = LlmRuntime(lambda: {'colab_credentials_file': str(cred)}, data_dir=root)

            rt._proxy({
                'endpoint': 'ep-l4-1',
                'runtimeProxyInfo': {'url': 'https://colab-proxy.example/', 'token': 'tok-initial', 'tokenExpiresInSeconds': 3600},
            })
            self.assertEqual(rt.handle['proxy_token'], 'tok-initial')
            first_exp = rt.handle['proxy_expires_at']

            # Subsequent 30s status() poll with a newly minted token must preserve tok-initial while >600s remain
            rt._proxy({
                'endpoint': 'ep-l4-1',
                'runtimeProxyInfo': {'url': 'https://colab-proxy.example/', 'token': 'tok-rotated-30s', 'tokenExpiresInSeconds': 3600},
            })
            self.assertEqual(rt.handle['proxy_token'], 'tok-initial')
            self.assertEqual(rt.handle['proxy_expires_at'], first_exp)

            # Near expiry (<600s remaining), _proxy rotates the token
            rt.handle['proxy_expires_at'] = main.time.time() + 120.0
            rt._proxy({
                'endpoint': 'ep-l4-1',
                'runtimeProxyInfo': {'url': 'https://colab-proxy.example/', 'token': 'tok-refreshed', 'tokenExpiresInSeconds': 3600},
            })
            self.assertEqual(rt.handle['proxy_token'], 'tok-refreshed')

            # Open warm WebSocket on same URL stays alive when token refreshes
            class _OpenWs:
                closed = False
                close_code = None

                async def close(self):
                    self.closed = True

            open_ws = _OpenWs()
            rt._proxy_idle.append({
                'kid': 'kid-warm-1',
                'ws': open_ws,
                'ws_cm': None,
                'session': 'sess-1',
                'url': 'https://colab-proxy.example',
                'token': 'tok-initial',
                'verified_at': main.time.monotonic(),
            })
            slot = await rt._acquire_proxy_slot('https://colab-proxy.example', 'tok-refreshed')
            self.assertIs(slot['ws'], open_ws)
            self.assertFalse(open_ws.closed)
            self.assertEqual(slot['token'], 'tok-refreshed')
            ensured = await rt._ensure_slot_ws(slot, 'https://colab-proxy.example', 'tok-refreshed')
            self.assertIs(ensured, open_ws)

    async def test_schedule_close_proxy_pool_deletes_non_control_remote_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = LlmRuntime(lambda: {}, data_dir=root)
            rt.handle = {
                'state': 'ready',
                'endpoint': 'ep-l4-1',
                'proxy_url': 'https://colab-proxy.example',
                'proxy_token': 'tok-1',
            }
            rt._control_kernel_id = 'kid-ctrl'
            rt._proxy_all = {'kid-ctrl', 'kid-proxy-1', 'kid-proxy-2'}
            deleted = []

            class _FakeDelClient:
                is_closed = False

                async def delete(self, url, **kw):
                    deleted.append(url.rsplit('/', 1)[-1])
                    return httpx.Response(204)

                async def aclose(self):
                    self.is_closed = True

            rt._proxy_http_client = _FakeDelClient()
            rt._schedule_close_proxy_pool()
            await asyncio.sleep(0.05)
            self.assertEqual(sorted(deleted), ['kid-proxy-1', 'kid-proxy-2'])

    async def test_ensure_ready_auto_heals_transient_disconnected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            rt = LlmRuntime(lambda: {'colab_credentials_file': str(cred)}, data_dir=root)
            rt.handle = {
                'state': 'disconnected',
                'engine': 'ninfer',
                'endpoint': 'ep-l4-live',
                'proxy_url': 'https://colab-proxy.example',
                'proxy_token': 'tok-1',
                'proxy_expires_at': main.time.time() + 3000,
                'model_alias': 'muse-glimmer',
            }

            async def fake_assignments(account_id=None):
                return [{
                    'endpoint': 'ep-l4-live',
                    'runtimeProxyInfo': {'url': 'https://colab-proxy.example', 'token': 'tok-1', 'tokenExpiresInSeconds': 3600},
                }]

            async def fake_execute(code, **kw):
                return {
                    'stdout': 'LLM_HEALTH:' + json.dumps({'ok': True, 'models': ['muse-glimmer'], 'memory': '21994, 23034'}) + '\n',
                    'stderr': '',
                    'executionError': None,
                }

            rt._assignments = fake_assignments
            rt.execute = fake_execute
            self.assertTrue(await rt.ensure_ready())
            self.assertEqual(rt.handle['state'], 'ready')

    def test_soniox_ws_finish_not_blocked_by_slow_partial(self):
        from starlette.testclient import TestClient
        import array as _array
        import base64 as _b64
        import time as _time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = main.Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'password_hash': main.password_hash('pw-test')})
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('raft-voice')['key']
            llm_rt = LlmRuntime(lambda: db.get('settings', 'main'), data_dir=root)
            llm_rt.handle = {
                'state': 'ready',
                'endpoint': 'ep-l4-asr',
                'proxy_url': 'https://colab-proxy.example',
                'proxy_token': 'tok-asr',
                'proxy_expires_at': _time.time() + 3600,
            }

            call_idx = 0
            partial_started = asyncio.Event()

            async def fake_proxy_http(method, path, *, payload=None, query=None, headers=None, timeout=300.0, port=None):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    # Simulate a slow PARTIAL preview (1.8s)
                    partial_started.set()
                    await asyncio.sleep(1.8)
                    body = json.dumps({'ok': True, 'text': '预览半句'}).encode('utf-8')
                    return 200, {}, body
                # Second call is FINISH -> returns immediately (20ms)
                await asyncio.sleep(0.02)
                body = json.dumps({'ok': True, 'text': '完整语音识别结果'}).encode('utf-8')
                return 200, {}, body

            llm_rt.proxy_http = fake_proxy_http

            # Build 900ms of voiced 16kHz mono PCM16 (>700ms hold_ms to trigger PARTIAL)
            tone_frame = _array.array('h', [2200 if (i % 20) < 10 else -2200 for i in range(320)]).tobytes()

            with (
                patch.dict(os.environ, {'DRAWING_ASR_PRIMARY': 'colab', 'DRAWING_LOCAL_ASR_UDS': ''}),
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'llm_runtime', llm_rt),
            ):
                client = TestClient(main.app)
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': False,
                        'language_hints': ['zh'],
                    }))
                    for _ in range(45):
                        ws.send_bytes(tone_frame)
                    _time.sleep(0.05)
                    t_stop = _time.monotonic()
                    ws.send_text('')  # FINISH
                    frames = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames.append(msg)
                        if msg.get('finished'):
                            break
                    elapsed = _time.monotonic() - t_stop

            # FINISH must NOT wait 1.8s for the slow PARTIAL!
            self.assertLess(elapsed, 0.8, f'FINISH was blocked by PARTIAL ({elapsed:.2f}s)')
            final_tokens = [tok['text'] for f in frames if f.get('finished') for tok in f.get('tokens', [])]
            self.assertEqual(final_tokens, ['完整语音识别结果'])

    async def test_direct_wg_fast_path_and_jupyter_ws_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cred = _write_colab_cred(root)
            wg_env = root / 'colab-wg.env'
            wg_env.write_text(
                'COLAB_WG_PEER_IP=10.0.0.41\n'
                'COLAB_WG_ADDRESS=10.0.0.41/32\n'
                'COLAB_WG_ENDPOINT=mu.jkingw.com:51820\n'
                'COLAB_WG_SERVER_PUBKEY=srv-pub\n'
                'COLAB_WG_PRIVATE_KEY=cli-priv\n',
                encoding='utf-8',
            )
            rt = LlmRuntime(lambda: {'colab_credentials_file': str(cred)}, data_dir=root, wg_env_path=wg_env)
            rt.handle = {
                'state': 'ready',
                'endpoint': 'ep-l4-wg',
                'port': 8090,
                'proxy_url': 'https://colab-proxy.example',
                'proxy_token': 'tok-wg',
                'proxy_expires_at': main.time.time() + 3600,
            }

            # Verify _build_boot_config injects wg_* fields without exposing them in public config
            boot_cfg = await rt._build_boot_config(rt._config)
            self.assertEqual(boot_cfg['wg_endpoint'], 'mu.jkingw.com:51820')
            self.assertNotIn('wg_private_key', rt.get_config())

            seen_direct_urls = []

            def fake_transport_ok(request: httpx.Request) -> httpx.Response:
                seen_direct_urls.append(str(request.url))
                return httpx.Response(200, json={'ok': True, 'via': 'direct-wg'})

            rt._direct_http_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_transport_ok))
            rt._direct_http_loop = asyncio.get_running_loop()

            code, _, body = await rt.proxy_http('GET', '/health', port=8782)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body.decode())['via'], 'direct-wg')
            self.assertEqual(seen_direct_urls, ['http://10.0.0.41:8782/health'])

            # Now simulate Direct-WG tunnel timeout -> must enter cooldown and fall back to Jupyter WS pool
            await rt._direct_http_client.aclose()

            def fake_transport_fail(request: httpx.Request) -> httpx.Response:
                raise httpx.ConnectTimeout('wg tunnel unreachable')

            rt._direct_http_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_transport_fail))

            ws_called = 0

            async def fake_acquire_slot(url, token):
                return {'kid': 'kid-fb', 'ws': object(), 'ws_cm': None, 'session': 's1', 'url': url, 'token': token}

            async def fake_ensure_ws(slot, url, token):
                nonlocal ws_called
                ws_called += 1

                class _FakeWs:
                    def __init__(self):
                        self._last_msgid = ''

                    async def send(self, raw):
                        self._last_msgid = json.loads(raw[12:].decode())['header']['msg_id']

                    def __aiter__(self):
                        msg_id = self._last_msgid
                        resp_line = 'LLM_HTTP:' + json.dumps({
                            'status': 200,
                            'headers': {'content-type': 'application/json'},
                            'body': json.dumps({'ok': True, 'via': 'jupyter-ws'}).encode().hex(),
                        })
                        import base64 as _b64
                        resp_line = 'LLM_HTTP:' + json.dumps({
                            'status': 200,
                            'headers': {'content-type': 'application/json'},
                            'body': _b64.b64encode(json.dumps({'ok': True, 'via': 'jupyter-ws'}).encode()).decode(),
                        }) + '\n'
                        frames = [
                            json.dumps({'parent_header': {'msg_id': msg_id}, 'header': {'msg_type': 'stream'}, 'content': {'name': 'stdout', 'text': resp_line}}),
                            json.dumps({'parent_header': {'msg_id': msg_id}, 'header': {'msg_type': 'execute_reply'}, 'content': {'status': 'ok'}}),
                            json.dumps({'parent_header': {'msg_id': msg_id}, 'header': {'msg_type': 'status'}, 'content': {'execution_state': 'idle'}}),
                        ]

                        async def _gen():
                            for fr in frames:
                                yield fr

                        return _gen()

                return _FakeWs()

            async def fake_release_slot(slot, **kw):
                return None

            rt._acquire_proxy_slot = fake_acquire_slot
            rt._ensure_slot_ws = fake_ensure_ws
            rt._release_proxy_slot = fake_release_slot

            code_fb, _, body_fb = await rt.proxy_http('GET', '/health', port=8782)
            self.assertEqual(code_fb, 200)
            self.assertEqual(json.loads(body_fb.decode())['via'], 'jupyter-ws')
            self.assertEqual(ws_called, 1)
            self.assertGreater(rt._direct_wg_cooldown_until, main.time.monotonic())
            await rt._close_proxy_pool()

    def test_asr_health_and_soniox_ws_failover_to_local_cpu_when_colab_offline_or_failing(self):
        from starlette.testclient import TestClient
        from .runtime import AdapterError
        import array as _array

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = main.Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'password_hash': main.password_hash('pw-test')})
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('raft-voice-ha')['key']
            llm_rt = LlmRuntime(lambda: db.get('settings', 'main'), data_dir=root)
            llm_rt.handle = {'state': 'off'}

            local_calls = []

            async def fake_local_asr(method, path, *, payload=None, timeout_s=15.0):
                local_calls.append((method, path))
                if path == '/health':
                    return 200, {'ok': True, 'status': 'ready', 'backend': '270kp-local-cpu', 'model': 'Qwen/Qwen3-ASR-0.6B'}
                return 200, {'ok': True, 'text': '本地高可用兜底识别成功'}

            tone_frame = _array.array('h', [2400 if (i % 20) < 10 else -2400 for i in range(320)]).tobytes()

            with (
                patch.dict(os.environ, {'DRAWING_ASR_PRIMARY': 'colab'}),
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'llm_runtime', llm_rt),
                patch.object(main, '_resolve_local_asr_endpoint', return_value=('/tmp/fake.sock', 'http://local-asr')),
                patch.object(main, '_request_local_asr', side_effect=fake_local_asr),
            ):
                client = TestClient(main.app)
                # 1) Colab state='off' -> /api/asr/health returns 200 local-cpu-fallback
                r_health = client.get('/api/asr/health', headers={'Authorization': f'Bearer {api_key}'})
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json()['tier'], 'local-cpu-fallback')

                # 2) Colab state='off' -> /api/asr/soniox/ws succeeds on local fallback
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': False,
                    }))
                    for _ in range(12):
                        ws.send_bytes(tone_frame)
                    ws.send_text('')
                    frames_off = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames_off.append(msg)
                        if msg.get('finished'):
                            break
                tokens_off = [tok['text'] for f in frames_off if f.get('finished') for tok in f.get('tokens', [])]
                self.assertEqual(tokens_off, ['本地高可用兜底识别成功'])

                # 3) Colab state='ready' but /transcribe raises AdapterError -> seamlessly fails over mid-stream!
                llm_rt.handle = {'state': 'ready', 'endpoint': 'ep-broken'}

                async def broken_colab_proxy(method, path, **kw):
                    raise AdapterError('Colab proxy 502')

                llm_rt.proxy_http = broken_colab_proxy
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': False,
                    }))
                    for _ in range(12):
                        ws.send_bytes(tone_frame)
                    ws.send_text('')
                    frames_failover = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames_failover.append(msg)
                        if msg.get('finished'):
                            break
                tokens_fo = [tok['text'] for f in frames_failover if f.get('finished') for tok in f.get('tokens', [])]
                self.assertEqual(tokens_fo, ['本地高可用兜底识别成功'])

    def test_local_cpu_primary_asr_offloads_partials_and_fails_over_to_colab(self):
        from starlette.testclient import TestClient
        from .runtime import AdapterError
        import array as _array

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = main.Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'password_hash': main.password_hash('pw-test')})
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('raft-voice-local-primary')['key']
            llm_rt = LlmRuntime(lambda: db.get('settings', 'main'), data_dir=root)
            llm_rt.handle = {'state': 'ready', 'endpoint': 'ep-l4-ready'}

            local_calls = []
            colab_calls = []
            fail_local = False

            async def fake_local_asr(method, path, *, payload=None, timeout_s=15.0):
                local_calls.append((method, path, bool((payload or {}).get('is_partial'))))
                if path == '/health':
                    return 200, {'ok': True, 'status': 'ready', 'backend': '270kp-local-cpu'}
                if fail_local:
                    raise AdapterError('local uds socket restarting')
                return 200, {'ok': True, 'text': '本机CPU主用极速出字'}

            async def fake_colab_proxy(method, path, *, payload=None, **kw):
                colab_calls.append((method, path))
                return 200, {}, json.dumps({'ok': True, 'text': 'Colab备路接管出字'}).encode('utf-8')

            llm_rt.proxy_http = fake_colab_proxy
            tone_frame = _array.array('h', [2400 if (i % 20) < 10 else -2400 for i in range(320)]).tobytes()

            with (
                patch.dict(os.environ, {'DRAWING_ASR_PRIMARY': 'local'}),
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'llm_runtime', llm_rt),
                patch.object(main, '_resolve_local_asr_endpoint', return_value=('/tmp/fake.sock', 'http://local-asr')),
                patch.object(main, '_request_local_asr', side_effect=fake_local_asr),
            ):
                client = TestClient(main.app)
                # 1) Default local primary health check hits local UDS immediately without probing Colab
                r_health = client.get('/api/asr/health', headers={'Authorization': f'Bearer {api_key}'})
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json()['tier'], 'local-cpu-primary')
                self.assertEqual(len(colab_calls), 0)

                # 2) Short utterance final goes straight to local CPU; Colab not touched for FINAL
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': False,
                    }))
                    for _ in range(12):
                        ws.send_bytes(tone_frame)
                    ws.send_text('')
                    frames = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames.append(msg)
                        if msg.get('finished'):
                            break
                tokens = [tok['text'] for f in frames if f.get('finished') for tok in f.get('tokens', [])]
                self.assertEqual(tokens, ['本机CPU主用极速出字'])
                self.assertEqual(len(colab_calls), 0)

                # 3) If local UDS fails, WS seamlessly fails over to Colab ASR
                fail_local = True
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': False,
                    }))
                    for _ in range(12):
                        ws.send_bytes(tone_frame)
                    ws.send_text('')
                    frames_fb = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames_fb.append(msg)
                        if msg.get('finished'):
                            break
                tokens_fb = [tok['text'] for f in frames_fb if f.get('finished') for tok in f.get('tokens', [])]
                self.assertEqual(tokens_fb, ['Colab备路接管出字'])
                self.assertEqual(len(colab_calls), 1)

        # Verify ninfer-serve payload normalization injects reasoning_effort='off' for Qwen4 when enable_thinking=False
        norm_q4 = main._normalize_llm_proxy_payload(
            '/v1/chat/completions',
            {'model': 'any', 'messages': [], 'chat_template_kwargs': {'enable_thinking': False}},
            {'engine': 'ninfer', 'enable_thinking': True},
            {'engine': 'ninfer', 'model_alias': 'qwen4-35b-a3b-unbound', 'loaded_models': ['qwen4-35b-a3b-unbound']},
        )
        self.assertEqual(norm_q4['model'], 'qwen4-35b-a3b-unbound')
        self.assertEqual(norm_q4['reasoning_effort'], 'off')

    def test_continuous_multi_clause_speech_never_overwrites_earlier_speech(self):
        from starlette.testclient import TestClient
        import array as _array
        import base64 as _b64
        import time as _time

        def make_voiced_200ms(tok_id: int) -> bytes:
            amp = 2000 + tok_id * 50
            return _array.array('h', [amp if (i % 20) < 10 else -amp for i in range(3200)]).tobytes()

        def make_silence_ms(ms: int) -> bytes:
            return _array.array('h', [10] * ((16000 * ms) // 1000)).tobytes()

        def decode_tagged_pcm(pcm_b64: str) -> str:
            raw = _b64.b64decode(pcm_b64)
            samples = _array.array('h')
            samples.frombytes(raw[:len(raw) - (len(raw) % 2)])
            seen = []
            for off in range(0, len(samples), 3200):
                blk = samples[off:off + 3200]
                if not blk:
                    continue
                pk = max(abs(x) for x in blk)
                if pk >= 1800:
                    tid = round((pk - 2000) / 50)
                    if not seen or seen[-1] != tid:
                        seen.append(tid)
            return ''.join(f'句{t}' for t in seen)

        def reconstruct_snapshots(frames):
            committed = []
            final_acc = ''
            snaps = []
            for m in frames:
                partial = ''
                for t in m.get('tokens', []):
                    txt = t.get('text', '')
                    if txt in ('<end>', '<fin>'):
                        if final_acc.strip():
                            committed.append(final_acc.strip())
                        final_acc = ''
                        continue
                    if t.get('is_final'):
                        final_acc += txt
                    else:
                        partial += txt
                if m.get('finished'):
                    if final_acc.strip():
                        committed.append(final_acc.strip())
                    final_acc = ''
                    snaps.append(''.join(committed))
                else:
                    full = ''.join(committed) + (final_acc + partial).strip()
                    if full:
                        snaps.append(full)
            return snaps

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = main.Database(root / 'studio.sqlite3')
            db.save('settings', {'id': 'main', 'password_hash': main.password_hash('pw-test')})
            auth_obj = main.Auth(db)
            api_key = auth_obj.key('raft-voice-continuous')['key']
            llm_rt = LlmRuntime(lambda: db.get('settings', 'main'), data_dir=root)
            llm_rt.handle = {'state': 'ready', 'endpoint': 'ep-l4-ready'}
            colab_calls = []

            async def fake_local_asr(method, path, *, payload=None, timeout_s=15.0):
                return 200, {'ok': True, 'text': decode_tagged_pcm((payload or {}).get('pcm_b64', ''))}

            async def fake_colab_proxy(method, path, *, payload=None, **kw):
                colab_calls.append((method, path))
                return 200, {}, b'{"ok":true,"text":"should-not-be-called"}'

            llm_rt.proxy_http = fake_colab_proxy

            with (
                patch.dict(os.environ, {'DRAWING_ASR_PRIMARY': 'local'}),
                patch.object(main, 'ASR_PARTIAL_INTERVAL_SEC', 0.0),
                patch.object(main, 'db', db),
                patch.object(main, 'auth', auth_obj),
                patch.object(main, 'llm_runtime', llm_rt),
                patch.object(main, '_resolve_local_asr_endpoint', return_value=('/tmp/fake.sock', 'http://local-asr')),
                patch.object(main, '_request_local_asr', side_effect=fake_local_asr),
            ):
                client = TestClient(main.app)
                # Stream 13s continuous multi-clause speech in tap mode (max_endpoint_delay_ms=3000)
                with client.websocket_connect(
                    '/api/asr/soniox/ws',
                    headers={'Authorization': f'Bearer {api_key}'},
                ) as ws:
                    ws.send_text(json.dumps({
                        'api_key': api_key,
                        'sample_rate': 16000,
                        'num_channels': 1,
                        'enable_endpoint_detection': True,
                        'max_endpoint_delay_ms': 3000,
                    }))
                    for tid in range(1, 5):
                        for _ in range(4):
                            ws.send_bytes(make_voiced_200ms(tid))
                        _time.sleep(0.005)
                    ws.send_bytes(make_silence_ms(920))
                    _time.sleep(0.02)
                    for tid in range(5, 14):
                        for _ in range(4):
                            ws.send_bytes(make_voiced_200ms(tid))
                        _time.sleep(0.005)
                    ws.send_bytes(make_silence_ms(360))
                    _time.sleep(0.02)
                    for tid in range(14, 17):
                        for _ in range(4):
                            ws.send_bytes(make_voiced_200ms(tid))
                        _time.sleep(0.005)
                    ws.send_text('')
                    frames = []
                    while True:
                        msg = json.loads(ws.receive_text())
                        frames.append(msg)
                        if msg.get('finished'):
                            break

                snaps = reconstruct_snapshots(frames)
                self.assertGreater(len(snaps), 4)
                for idx in range(1, len(snaps)):
                    self.assertTrue(
                        snaps[idx].startswith(snaps[idx - 1]),
                        f'Old speech overwritten: {snaps[idx - 1]!r} -> {snaps[idx]!r}',
                    )
                self.assertEqual(snaps[-1], ''.join(f'句{t}' for t in range(1, 17)))
                # Confirm 0 Colab calls even when Colab state == ready
                self.assertEqual(len(colab_calls), 0)


if __name__ == '__main__':
    unittest.main()
