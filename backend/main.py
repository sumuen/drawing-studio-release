"""Drawing Studio: independent, single-user ComfyUI control plane."""
import array
import asyncio
import base64
import collections
import copy
import html
import inspect
import io
import json
import logging
import math
import mimetypes
import os
import secrets
import shutil
import stat
import sys
import time
import uuid
import weakref
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from .database import Database
from .auth import Auth, password_hash, password_hash_async
from .gallery import Gallery, normalize_project_name, record_project

mimetypes.add_type('image/webp', '.webp')
mimetypes.add_type('video/webm', '.webm')
mimetypes.add_type('application/manifest+json', '.webmanifest')

ROOT = Path(os.environ.get('DRAWING_ROOT', str(Path(__file__).resolve().parent.parent)))
DATA = Path(os.environ.get('DRAWING_DATA', str(ROOT / 'data')))
DATA.mkdir(parents=True, exist_ok=True)
db = Database(DATA / 'studio.sqlite3')
initial = db.get('settings', 'main')
if not initial:
    private = DATA / 'admin-password'
    password = os.environ.get('DRAWING_PASSWORD') or secrets.token_urlsafe(18)
    private.write_text(password, encoding='utf-8')
    private.chmod(0o600)
    db.save('settings', {'id': 'main', 'password_hash': password_hash(password), 'theme': 'system', 'mode': 'temporary', 'comfy_workers': 1, 'idle_minutes': 60, 'drive_root_name': 'DrawingStudio', 'prune_local_after_archive': True})
    if os.environ.get('DRAWING_PRINT_INITIAL_PASSWORD') == '1':
        print(f'[Drawing Studio] 初始管理员密码 (data/admin-password): {password}', flush=True)
auth = Auth(db)
listeners = set()
runtime = llm_runtime = cu_ledger = drive = comfy = workflows = tasks = gallery = oauth_flows = model_downloader = None
background = set()
log = logging.getLogger(__name__)
last_sync_activity = 0.0


def _active_runtimes_snapshot():
    rows = []
    active_states = {
        'allocating', 'waiting_for_capacity', 'bootstrapping',
        'downloading_binary', 'downloading_model', 'starting_llm',
        'syncing', 'starting', 'starting_comfy', 'ready',
    }
    for sc, rt in (('image', runtime), ('llm', llm_runtime)):
        if rt is None:
            continue
        h = getattr(rt, 'handle', None) or {}
        ep = h.get('endpoint')
        if ep or h.get('state') in active_states:
            aid = rt._effective_account_id() if hasattr(rt, '_effective_account_id') else (h.get('colab_account') or 'default')
            rows.append({
                'scope': sc,
                'account_id': aid,
                'gpu': h.get('actual_gpu') or h.get('gpu'),
                'model': h.get('model_alias'),
                'endpoint': ep,
                'active': bool(ep),
            })
    return rows


def _protected_for_image():
    if llm_runtime is None:
        return []
    ep = (getattr(llm_runtime, 'handle', None) or {}).get('endpoint')
    return [ep] if ep else []


def _protected_for_llm():
    if runtime is None:
        return []
    ep = (getattr(runtime, 'handle', None) or {}).get('endpoint')
    return [ep] if ep else []


def _touch_runtime_activity(at=None, *, sync=False):
    global last_sync_activity
    ts = float(at if at is not None else time.time())
    if sync:
        last_sync_activity = ts if at is not None else max(last_sync_activity, ts)
    if runtime is not None and hasattr(runtime, 'touch_activity'):
        return runtime.touch_activity(at)
    return ts


def _oauth_manager():
    global oauth_flows
    if oauth_flows is None:
        from .oauth_flow import OAuthFlowManager
        oauth_flows = OAuthFlowManager(runtime, drive)
    return oauth_flows


def settings():
    return db.get('settings', 'main') or {}


_GPU_MODEL_ACTIVE_STATUSES = {'ready', 'cached'}
_GPU_MODEL_SYNC_STATUSES = {'downloading', 'queued_sync', 'verifying', 'cancelled', 'error'}


def _reset_gpu_model_states(*, reason=None, new_endpoint=None, include_syncing=True):
    """Reset ephemeral GPU model statuses back to Drive on shutdown/reset/new instance."""
    if db is None:
        return 0
    targets = _GPU_MODEL_ACTIVE_STATUSES | (_GPU_MODEL_SYNC_STATUSES if include_syncing else set())
    updated = []
    for row in db.list('models'):
        if row.get('status') in targets or row.get('gpu_path'):
            saved = db.save('models', {
                'id': row['id'],
                'status': 'drive',
                'stage': 'drive',
                'gpu_path': None,
                'downloaded_bytes': 0,
                'download_progress': None,
                'error': None,
            })
            updated.append(saved)
    if new_endpoint is not None:
        db.save('settings', {'id': 'main', 'last_gpu_endpoint': str(new_endpoint)})
    if updated:
        log.info('Reset %d GPU model statuses (%s)', len(updated), reason or 'runtime_change')
        emit('models', updated)
    return len(updated)


def emit(event, payload=None):
    if event == 'runtime' and isinstance(payload, dict) and db is not None:
        st = payload.get('state') or payload.get('status')
        ep = payload.get('endpoint') or ''
        if st == 'off':
            _reset_gpu_model_states(reason='runtime_off', new_endpoint='')
        elif st == 'ready' and ep:
            prev_ep = (db.get('settings', 'main') or {}).get('last_gpu_endpoint') or ''
            if prev_ep and prev_ep != ep:
                _reset_gpu_model_states(reason='endpoint_changed', new_endpoint=ep)
            elif prev_ep != ep:
                db.save('settings', {'id': 'main', 'last_gpu_endpoint': ep})
            if comfy is not None and hasattr(comfy, 'schedule_prewarm'):
                comfy.schedule_prewarm()
    message = {'event': event, 'data': payload}
    for queue in tuple(listeners):
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(message)
        except asyncio.QueueFull:
            pass


def spawn(coroutine):
    task = asyncio.create_task(coroutine)
    background.add(task)
    def finished(done):
        background.discard(done)
        if not done.cancelled():
            exc = done.exception()
            if exc is not None:
                log.error('Background task failed: %r', exc, exc_info=exc)
                emit('error', {'message': str(exc)})
    task.add_done_callback(finished)
    return task


@asynccontextmanager
async def lifespan(app):
    global runtime, llm_runtime, cu_ledger, drive, comfy, workflows, tasks, gallery, oauth_flows, model_downloader
    from .cu_accounting import CuLedger
    from .llm_runtime import LlmRuntime
    from .runtime import Runtime
    from .drive import Drive
    from .comfy import Comfy
    from .workflows import WorkflowStore
    from .tasks import Tasks
    from .oauth_flow import OAuthFlowManager
    from .model_downloader import DriveModelDownloader
    cu_ledger = CuLedger(DATA / 'cu_ledger.json')
    runtime = Runtime(
        settings,
        emit,
        cu_ledger=cu_ledger,
        protected_endpoints=_protected_for_image,
        scope='image',
        active_runtimes_provider=_active_runtimes_snapshot,
    )
    drive = Drive(settings)
    llm_runtime = LlmRuntime(
        settings,
        emit,
        cu_ledger=_get_cu_ledger(),
        protected_endpoints=_protected_for_llm,
        scope='llm',
        active_runtimes_provider=_active_runtimes_snapshot,
        data_dir=DATA,
        drive=lambda: drive,
        models_provider=lambda: db.list('models'),
    )
    comfy = Comfy(runtime, data_dir=DATA)
    workflows = WorkflowStore(DATA)
    sync_res = workflows.sync_bundled(ROOT / 'workflows')
    if sync_res['added']:
        log.info('Synced %d bundled workflow preset(s): %s', len(sync_res['added']), ', '.join(sync_res['added']))
    gallery = Gallery(db, drive, DATA, settings=settings)
    oauth_flows = OAuthFlowManager(runtime, drive)
    model_downloader = DriveModelDownloader(
        db,
        drive,
        lambda: runtime,
        lambda: llm_runtime,
        emit,
        DATA,
        allow_private_urls=os.environ.get('DRAWING_DOWNLOAD_ALLOW_PRIVATE', '').strip().lower() in {'1', 'true', 'yes'},
    )
    tasks = Tasks(db, runtime, comfy, drive, workflows, emit, gallery=gallery, sync_model=sync_model)
    await tasks.start()
    if runtime.handle.get('state') == 'ready' and runtime.handle.get('endpoint') and hasattr(comfy, 'schedule_prewarm'):
        comfy.schedule_prewarm()
    if llm_runtime.handle.get('state') == 'ready' and llm_runtime.handle.get('endpoint'):
        llm_runtime._schedule_prewarm()
    watchdog = spawn(idle_watchdog())
    yield
    watchdog.cancel()
    if model_downloader is not None:
        await model_downloader.shutdown()
    for task in tuple(sync_tasks.values()):
        task.cancel()
    if sync_tasks:
        await asyncio.gather(*sync_tasks.values(), return_exceptions=True)
    await tasks.stop()
    if comfy is not None and hasattr(comfy, 'close'):
        await comfy.close(delete_remote=True)
    if llm_runtime is not None:
        await llm_runtime._close_proxy_pool(delete_remote=True)
    if gallery and hasattr(gallery, 'close'):
        await gallery.close()
    if drive and hasattr(drive, 'aclose'):
        await drive.aclose()
    for task in background:
        task.cancel()


app = FastAPI(title='Drawing Studio', version='1.1.2', lifespan=lifespan)


@app.middleware('http')
async def authenticate(request: Request, call_next):
    protected = request.url.path.startswith(('/api/', '/v1/', '/comfy/'))
    public_paths = {
        '/api/auth/login',
        '/api/auth/status',
        '/api/health',
        '/api/oauth/colab/callback',
        '/api/oauth/drive/callback',
    }
    if protected and request.url.path not in public_paths:
        try:
            request.state.identity = auth.check(request)
        except HTTPException as exc:
            if (
                exc.status_code == 401
                and request.method == 'GET'
                and request.url.path == '/comfy/'
                and 'text/html' in (request.headers.get('accept') or '').lower()
            ):
                return RedirectResponse('/', status_code=302)
            return JSONResponse({'detail': exc.detail}, status_code=exc.status_code, headers=getattr(exc, 'headers', None))
    started = time.monotonic()
    response = await call_next(request)
    if request.url.path.startswith(('/v1/', '/api/llm/v1/')):
        db.save('requests', {'path': request.url.path, 'status': response.status_code, 'duration': round(time.monotonic() - started, 3), 'key_id': getattr(request.state, 'identity', '')})
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


@app.exception_handler(ValueError)
async def invalid_value(request, exc):
    return JSONResponse({'detail': str(exc)}, status_code=400)


@app.exception_handler(RuntimeError)
async def runtime_error(request, exc):
    return JSONResponse({'detail': str(exc)}, status_code=503)


@app.get('/api/health')
async def health():
    return {'ok': True, 'version': '1.1.2'}


@app.get('/api/auth/status')
async def auth_status(request: Request):
    try:
        auth.check(request)
        return {'authenticated': True}
    except HTTPException:
        return {'authenticated': False}


@app.post('/api/auth/login')
async def login(request: Request):
    client_ip = (request.client.host if request.client else None) or 'unknown'
    auth.check_login_rate_limit(client_ip)
    body = await request.json()
    password = body.get('password', '') if isinstance(body, dict) else ''
    token = await auth.login_async(password, client_ip=client_ip)
    response = JSONResponse({'ok': True})
    response.set_cookie('drawing_session', token, httponly=True, samesite='lax', secure=request.url.scheme == 'https', max_age=86400 * 30)
    return response


@app.post('/api/auth/logout')
async def logout(request: Request):
    auth.revoke_session(request.cookies.get('drawing_session', ''))
    response = JSONResponse({'ok': True})
    response.delete_cookie('drawing_session')
    return response


PRIVATE_FIELDS = {'password_hash', 'colab_credentials', 'drive_credentials', 'colab_refresh_token', 'drive_refresh_token', 'client_secret', 'proxy_token'}


def _invalidate_task_caches():
    if tasks and hasattr(tasks, 'invalidate_object_info'):
        tasks.invalidate_object_info()


@app.get('/api/settings')
async def get_settings():
    result = {k: v for k, v in settings().items() if k not in PRIVATE_FIELDS and 'token' not in k and 'secret' not in k and 'credential' not in k}
    if runtime and drive:
        st = _oauth_manager().all_status()
        result['drive_configured'] = st['drive']['configured']
        result['colab_configured'] = st['colab']['configured']
        result['drive_account_email'] = st['drive']['account_email']
        result['colab_account_email'] = st['colab']['account_email']
        result['active_colab_account'] = st.get('active_colab_account') or 'default'
        result['colab_accounts'] = [
            {
                'id': acc['id'],
                'label': acc.get('label') or acc['id'],
                'configured': bool(acc.get('configured')),
                'account_email': acc.get('account_email') or '',
                'active': bool(acc.get('active')),
                'path_hint': acc.get('path_hint') or '',
            }
            for acc in st.get('colab_accounts') or []
        ]
    else:
        result['drive_configured'] = bool(drive and drive.oauth.path.is_file())
        result['colab_configured'] = bool(runtime and runtime.oauth.path.is_file())
        result['drive_account_email'] = ''
        result['colab_account_email'] = ''
        result['active_colab_account'] = result.get('active_colab_account') or 'default'
        result['colab_accounts'] = result.get('colab_accounts') or []
    if result.get('prune_local_after_archive') is None:
        result['prune_local_after_archive'] = True
    if result.get('comfy_workers') is None:
        result['comfy_workers'] = 1
    if drive and not result.get('drive_folder_url'):
        try:
            cached = drive._folders or {}
            if cached.get('root'):
                result['drive_folder_url'] = 'https://drive.google.com/drive/folders/' + cached['root']
        except AttributeError:
            pass
    return result


def _is_runtime_active_for_account_switch():
    if runtime is None:
        return False
    h = getattr(runtime, 'handle', None) or {}
    return bool(h.get('endpoint') or h.get('state') in {
        'allocating', 'waiting_for_capacity', 'bootstrapping', 'syncing',
        'starting', 'starting_comfy', 'ready', 'stopping', 'allocation_unknown',
    })


WRITABLE_SETTINGS_FIELDS = frozenset({
    'theme',
    'drive_folder_url',
    'drive_root_id',
    'drive_root_name',
    'drive_folders',
    'prune_local_after_archive',
    'mode',
    'high_ram',
    'comfy_workers',
    'idle_minutes',
    'comfy_url',
    'comfy_ref',
    'custom_nodes',
    'active_colab_account',
    'password',
})


@app.patch('/api/settings')
async def update_settings(request: Request):
    from .runtime import normalize_colab_account_id
    raw_patch = await request.json()
    if not isinstance(raw_patch, dict):
        raise HTTPException(400, '设置内容必须是 JSON 对象')
    patch = {k: v for k, v in raw_patch.items() if k in WRITABLE_SETTINGS_FIELDS}
    password_changed = False
    new_password = patch.pop('password', None)
    if isinstance(new_password, str) and new_password:
        patch['password_hash'] = await password_hash_async(new_password)
        password_changed = True
    if 'active_colab_account' in patch:
        try:
            target_account = normalize_colab_account_id(patch['active_colab_account'])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        current_active = (settings().get('active_colab_account') or 'default')
        if target_account != current_active and _is_runtime_active_for_account_switch():
            raise HTTPException(409, '当前机器正在运行或启动中，请先关机再切换 Colab 账号')
        patch['active_colab_account'] = target_account
        if runtime is not None:
            runtime._quota = None
            runtime._quota_checked = 0.0
    if 'comfy_workers' in patch:
        raw_workers = patch['comfy_workers']
        if isinstance(raw_workers, bool):
            raise HTTPException(400, 'ComfyUI 并发数须为 1 或 2')
        try:
            workers = int(raw_workers)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, 'ComfyUI 并发数须为 1 或 2') from exc
        patch['comfy_workers'] = max(1, min(2, workers))
    if patch:
        patch['id'] = 'main'
        db.save('settings', patch)
    if 'comfy_workers' in patch:
        if tasks is not None:
            async with tasks._cond:
                tasks._cond.notify_all()
        if (
            patch['comfy_workers'] >= 2
            and runtime is not None
            and hasattr(runtime, 'ensure_extra_workers')
            and (getattr(runtime, 'handle', None) or {}).get('state') == 'ready'
        ):
            async def _hot_launch_extra_workers(target_workers):
                try:
                    await runtime.ensure_extra_workers(target_workers)
                    if tasks is not None:
                        await tasks._refresh_active_ports(force=True)
                        async with tasks._cond:
                            tasks._cond.notify_all()
                except Exception as exc:
                    log.warning('Hot-launching extra ComfyUI workers failed: %s', exc)
            spawn(_hot_launch_extra_workers(patch['comfy_workers']))
    if drive and any(k.startswith('drive_') for k in patch):
        if hasattr(drive, 'reset_folder_cache'):
            drive.reset_folder_cache()
        else:
            drive._folders = None
    used_session_cookie = bool(
        password_changed
        and request.cookies.get('drawing_session')
        and not (request.headers.get('authorization') or '').lower().startswith('bearer ')
        and auth.has_session_token(request.cookies.get('drawing_session'))
    )
    if password_changed:
        auth.invalidate_sessions()
    result = await get_settings()
    if password_changed and used_session_cookie:
        new_token = auth.issue_session()
        response = JSONResponse(result)
        response.set_cookie('drawing_session', new_token, httponly=True, samesite='lax', secure=request.url.scheme == 'https', max_age=86400 * 30)
        return response
    return result


@app.get('/api/keys')
async def list_keys():
    return [{k: v for k, v in r.items() if k != 'hash'} for r in db.list('keys')]


@app.post('/api/keys')
async def create_key(request: Request):
    return auth.key((await request.json()).get('name', ''))


@app.delete('/api/keys/{key_id}')
async def revoke_key(key_id: str):
    db.save('keys', {'id': key_id, 'revoked': True})
    return {'ok': True}


@app.get('/api/requests')
async def request_log():
    return db.list('requests')


@app.get('/api/oauth/status')
async def oauth_status(request: Request):
    return _oauth_manager().all_status(request)


@app.post('/api/oauth/{purpose}/start')
async def oauth_start(purpose: str, request: Request):
    from .oauth_flow import resolve_callback_url
    raw = await request.body()
    body = json.loads(raw) if raw else {}
    return _oauth_manager().start(purpose, body, callback_url=resolve_callback_url(request, purpose))


@app.post('/api/oauth/{purpose}/exchange')
async def oauth_exchange(purpose: str, request: Request):
    body = await request.json()
    return await _oauth_manager().exchange(
        purpose,
        flow_id=body.get('flow_id'),
        state=body.get('state'),
        code_or_url=body.get('code_or_url') or body.get('code') or '',
    )


def _oauth_callback_html(*, purpose: str, ok: bool, account_email: str = '', error: str = '') -> str:
    label = 'Google Colab' if purpose == 'colab' else 'Google Drive'
    title = f'{label} 授权完成' if ok else f'{label} 授权未完成'
    heading = html.escape(title)
    detail = (
        f'已绑定账号：{html.escape(account_email)}。你可以关闭此窗口并返回 Drawing Studio。'
        if ok and account_email
        else '授权凭据已安全保存至服务端，请关闭此窗口返回 Drawing Studio。'
        if ok
        else html.escape(error or '授权失败')
    )
    payload_json = json.dumps(
        {
            'type': 'studio:oauth-complete',
            'purpose': purpose,
            'ok': ok,
            'account_email': account_email,
            'error': error,
        },
        ensure_ascii=False,
    ).replace('<', '\\u003c')
    badge_bg = '#dcfce7' if ok else '#fee2e2'
    badge_fg = '#15803d' if ok else '#b91c1c'
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{heading}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; min-height: 100vh; display: grid; place-items: center; background: #f6f7f9; color: #15171c; padding: 20px; }}
    .card {{ max-width: 460px; width: 100%; background: #fff; border: 1px solid #e2e6ed; border-radius: 14px; padding: 24px; box-shadow: 0 8px 28px rgba(0,0,0,.06); }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; background: {badge_bg}; color: {badge_fg}; margin-bottom: 12px; }}
    h1 {{ font-size: 18px; margin: 0 0 10px; }}
    p {{ font-size: 14px; line-height: 1.6; color: #4b5563; margin: 0 0 16px; word-break: break-word; }}
    button {{ border: 1px solid #d1d5db; background: #14171f; color: #fff; border-radius: 9px; padding: 8px 14px; font-size: 13px; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="card">
    <span class="badge">{'SUCCESS' if ok else 'ERROR'}</span>
    <h1>{heading}</h1>
    <p>{detail}</p>
    <button type="button" onclick="window.close()">关闭窗口</button>
  </div>
  <script>
    (function () {{
      var msg = {payload_json};
      try {{
        if (window.opener && window.location && window.location.origin) {{
          window.opener.postMessage(msg, window.location.origin);
        }}
      }} catch (e) {{}}
      if (msg.ok) {{
        setTimeout(function () {{ try {{ window.close(); }} catch (e) {{}} }}, 1200);
      }}
    }})();
  </script>
</body>
</html>"""


@app.get('/api/oauth/{purpose}/callback')
async def oauth_callback(purpose: str, request: Request, code: str = '', state: str = '', error: str = '', error_description: str = ''):
    from .oauth_flow import validate_purpose
    from .runtime import AdapterError
    safe_purpose = purpose
    try:
        safe_purpose = validate_purpose(purpose)
        if error:
            detail = f'{error}: {error_description}' if error_description else error
            raise ValueError(f'Google 授权被拒绝或取消（{detail}）')
        res = await _oauth_manager().exchange(safe_purpose, state=state, code_or_url=code)
        return HTMLResponse(_oauth_callback_html(purpose=safe_purpose, ok=True, account_email=res.get('account_email', '')))
    except (ValueError, AdapterError) as exc:
        return HTMLResponse(_oauth_callback_html(purpose=safe_purpose, ok=False, error=str(exc)), status_code=400)


@app.post('/api/oauth/{purpose}/import')
async def oauth_import(purpose: str, request: Request):
    return await _oauth_manager().import_credentials(purpose, await request.json())


@app.post('/api/oauth/{purpose}/test')
async def oauth_test(purpose: str, account_id: str | None = None):
    return await _oauth_manager().test_connection(purpose, account_id=account_id)


@app.delete('/api/oauth/{purpose}')
async def oauth_disconnect(purpose: str, account_id: str | None = None):
    return _oauth_manager().disconnect(purpose, account_id=account_id)


@app.get('/api/oauth/colab/accounts')
async def oauth_colab_accounts(request: Request):
    from .oauth_flow import resolve_callback_url
    return {
        'active_colab_account': runtime.oauth.active_account_id if runtime else 'default',
        'accounts': _oauth_manager().colab_accounts(callback_url=resolve_callback_url(request, 'colab')),
    }


@app.post('/api/oauth/colab/accounts')
async def oauth_create_colab_account(request: Request):
    from .oauth_flow import resolve_callback_url
    body = await request.json()
    try:
        res = _oauth_manager().create_colab_account(
            db,
            account_id=body.get('account_id') or body.get('id'),
            label=body.get('label'),
            callback_url=resolve_callback_url(request, 'colab'),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    return res


def _is_llm_runtime_active_for_account_switch():
    if llm_runtime is None:
        return False
    h = getattr(llm_runtime, 'handle', None) or {}
    return bool(h.get('endpoint') or h.get('state') in {
        'allocating', 'waiting_for_capacity', 'bootstrapping',
        'downloading_binary', 'downloading_model', 'starting_llm',
        'ready', 'stopping', 'allocation_unknown',
    })


@app.delete('/api/oauth/colab/accounts/{account_id}')
async def oauth_delete_colab_account(account_id: str, request: Request):
    from .oauth_flow import resolve_callback_url
    from .runtime import normalize_colab_account_id
    try:
        target = normalize_colab_account_id(account_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    bound = (getattr(runtime, 'handle', None) or {}).get('colab_account') if runtime else None
    if _is_runtime_active_for_account_switch() and bound == target:
        raise HTTPException(409, '该 Colab 账号正在运行或抢卡中，请先关机或停止抢卡后再删除')
    llm_bound = (getattr(llm_runtime, 'handle', None) or {}).get('colab_account') if llm_runtime else None
    if _is_llm_runtime_active_for_account_switch() and llm_bound == target:
        raise HTTPException(409, '该 Colab 账号正在运行大模型或抢卡中，请先关闭大模型后再删除')
    try:
        return _oauth_manager().delete_colab_account(
            db,
            target,
            callback_url=resolve_callback_url(request, 'colab'),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post('/api/oauth/colab/active')
async def oauth_select_colab_account(request: Request):
    from .runtime import normalize_colab_account_id
    body = await request.json()
    try:
        target = normalize_colab_account_id(body.get('account_id'))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    current = (settings().get('active_colab_account') or 'default')
    if target != current and _is_runtime_active_for_account_switch():
        raise HTTPException(409, '当前机器正在运行或启动中，请先关机再切换 Colab 账号')
    patch = {'id': 'main', 'active_colab_account': target}
    if body.get('label'):
        meta = [dict(x) for x in (settings().get('colab_accounts') or []) if isinstance(x, dict) and x.get('id')]
        existing = next((x for x in meta if x.get('id') == target), None)
        if existing:
            existing['label'] = str(body['label']).strip()
        else:
            meta.append({'id': target, 'label': str(body['label']).strip()})
        patch['colab_accounts'] = meta
    db.save('settings', patch)
    if runtime is not None:
        runtime._quota = None
        runtime._quota_checked = 0.0
    if llm_runtime is not None:
        llm_runtime._quota = None
        llm_runtime._quota_checked = 0.0
    return {
        'ok': True,
        'active_colab_account': target,
        'status': _oauth_manager().all_status(request),
    }


@app.get('/api/runtime')
async def runtime_status():
    state = await runtime.status()
    state['queue_count'] = db.active_task_count() if hasattr(db, 'active_task_count') else len([t for t in db.list('tasks') if t['status'] in {'queued', 'running'}])
    state['comfy_url'] = '/comfy/' if state.get('state') == 'ready' else None
    return state


@app.get('/api/runtime/gpus')
async def gpu_list(account_id: str | None = None):
    return await runtime.gpus(account_id=account_id)


@app.get('/api/runtime/logs')
async def runtime_logs():
    return (await runtime.status()).get('logs', [])


@app.post('/api/runtime/start', status_code=202)
async def start_runtime(request: Request):
    from .runtime import HIGH_RAM_FIXED_GPUS, normalize_colab_account_id
    body = await request.json()
    gpu, mode = body.get('gpu', 'G4'), body.get('mode', settings().get('mode', 'temporary'))
    raw_account = body.get('account_id') or body.get('colab_account')
    account_id = None
    if raw_account is not None and str(raw_account).strip() != '':
        try:
            account_id = normalize_colab_account_id(raw_account)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    raw_high_ram = body.get('high_ram')
    high_ram = bool(raw_high_ram) if raw_high_ram is not None else None
    policy_kwargs = {
        'gpu_strategy': body.get('gpu_strategy', 'single'),
        'fallback_gpus': body.get('fallback_gpus'),
        'min_vram_gb': body.get('min_vram_gb', 0),
        'auto_retry': body.get('auto_retry'),
        'max_retries': body.get('max_retries'),
        'retry_interval': body.get('retry_interval'),
        'high_ram': high_ram,
    }
    try:
        accepted = runtime.reserve_start(gpu, mode, account_id=account_id, **policy_kwargs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    settings_patch = {}
    if account_id is not None and account_id != (settings().get('active_colab_account') or 'default'):
        settings_patch['active_colab_account'] = account_id
        runtime._quota = None
        runtime._quota_checked = 0.0
    primary_upper = str(gpu or '').strip().upper()
    can_persist_high_ram = policy_kwargs['gpu_strategy'] == 'fallback' or primary_upper not in HIGH_RAM_FIXED_GPUS
    if high_ram is not None and can_persist_high_ram and bool(settings().get('high_ram')) != high_ram:
        settings_patch['high_ram'] = high_ram
    if settings_patch:
        db.save('settings', {'id': 'main', **settings_patch})
    _reset_gpu_model_states(reason='runtime_starting', new_endpoint='')
    spawn(runtime.start(gpu, mode, reserved=True, account_id=account_id, **policy_kwargs))
    return accepted


@app.post('/api/runtime/stop')
async def stop_runtime():
    if comfy is not None and hasattr(comfy, 'close'):
        await comfy.close(delete_remote=False)
    res = await runtime.stop(reason='手动关机', trigger='manual')
    _reset_gpu_model_states(reason='manual_stop', new_endpoint='')
    _invalidate_task_caches()
    return res


@app.post('/api/runtime/reset')
async def reset_runtime():
    if comfy is not None and hasattr(comfy, 'close'):
        await comfy.close(delete_remote=False)
    res = await runtime.reset()
    _reset_gpu_model_states(reason='runtime_reset', new_endpoint='')
    _invalidate_task_caches()
    return res


@app.post('/api/runtime/recover')
async def recover_runtime():
    if comfy is not None and hasattr(comfy, 'close'):
        await comfy.close(delete_remote=False)
    res = await runtime.reset()
    _reset_gpu_model_states(reason='runtime_recover', new_endpoint='')
    _invalidate_task_caches()
    return res


@app.post('/api/runtime/restart')
async def restart_comfy():
    if comfy is not None and hasattr(comfy, 'clear_asset_cache'):
        comfy.clear_asset_cache()
    res = await runtime.restart_comfy()
    _invalidate_task_caches()
    if comfy is not None and hasattr(comfy, 'schedule_prewarm'):
        comfy.schedule_prewarm()
    return res


def _has_active_gpu_work():
    has_active = db.active_task_count() > 0 if hasattr(db, 'active_task_count') else any(t['status'] in {'queued', 'running'} for t in db.list('tasks'))
    return has_active or any(lock.locked() for lock in sync_locks.values()) or any(not t.done() for t in sync_tasks.values())


def _effective_runtime_mode(state, config):
    mode = (state or {}).get('mode') or (config or {}).get('mode') or 'temporary'
    return str(mode).strip().lower()


def _compute_idle_anchor(state, *, now=None):
    cur = float(now if now is not None else time.time())
    ready_at = (state or {}).get('ready_at')
    floor = float(ready_at) if ready_at is not None else float((state or {}).get('last_activity') or (state or {}).get('started_at') or cur)
    candidates = [floor]
    for raw in (
        (state or {}).get('last_activity'),
        getattr(runtime, 'last_activity', None),
        getattr(tasks, 'last_activity', None),
        last_sync_activity,
    ):
        if raw is None:
            continue
        val = float(raw)
        if floor <= val <= cur + 5.0:
            candidates.append(val)
    return max(candidates)


async def idle_watchdog_tick(*, now=None):
    if runtime is None:
        return False
    state = await runtime.status()
    config = settings()
    if state.get('state') != 'ready' or _effective_runtime_mode(state, config) == 'persistent':
        return False
    if _has_active_gpu_work():
        return False
    try:
        idle_minutes = float(config.get('idle_minutes', 60))
    except (TypeError, ValueError):
        idle_minutes = 60.0
    threshold_s = max(1.0, idle_minutes) * 60.0
    cur = float(now if now is not None else time.time())
    last = _compute_idle_anchor(state, now=cur)
    idle_s = cur - last
    if idle_s <= threshold_s:
        return False
    # Re-check live queue, syncs, mode, and runtime activity right before stopping to prevent race shutdowns.
    latest_handle = runtime.handle if isinstance(getattr(runtime, 'handle', None), dict) else {}
    latest_state = {**state, **latest_handle}
    if 'last_activity' in state and state.get('last_activity') is not None:
        h_act = latest_handle.get('last_activity')
        s_act = float(state['last_activity'])
        latest_state['last_activity'] = max(s_act, float(h_act)) if h_act is not None else s_act
    latest_config = settings()
    if latest_state.get('state') != 'ready' or _effective_runtime_mode(latest_state, latest_config) == 'persistent':
        return False
    if _has_active_gpu_work():
        return False
    if now is None:
        cur = time.time()
    latest_last = _compute_idle_anchor(latest_state, now=cur)
    idle_s = cur - latest_last
    if idle_s <= threshold_s:
        return False
    idle_min = idle_s / 60.0
    reason = f'空闲超时自动关机（已空闲 {idle_min:.1f} 分钟 > 阈值 {idle_minutes:g} 分钟）'
    log.info('Idle watchdog stopping runtime: %s (mode=%s, ready_at=%s, anchor=%s)',
             reason, _effective_runtime_mode(latest_state, latest_config), latest_state.get('ready_at'), latest_last)
    if comfy is not None and hasattr(comfy, 'close'):
        await comfy.close(delete_remote=False)
    await runtime.stop(reason=reason, trigger='idle_watchdog', require_ready=True)
    _reset_gpu_model_states(reason='idle_watchdog', new_endpoint='')
    _invalidate_task_caches()
    return True


def _get_cu_ledger():
    global cu_ledger
    if cu_ledger is None:
        from .cu_accounting import CuLedger
        cu_ledger = CuLedger(DATA / 'cu_ledger.json')
    return cu_ledger


def _get_llm_runtime():
    global llm_runtime
    if llm_runtime is None:
        from .llm_runtime import LlmRuntime
        llm_runtime = LlmRuntime(
            settings,
            emit,
            cu_ledger=_get_cu_ledger(),
            protected_endpoints=_protected_for_llm,
            scope='llm',
            active_runtimes_provider=_active_runtimes_snapshot,
            data_dir=DATA,
            drive=drive,
            models_provider=lambda: db.list('models'),
        )
    return llm_runtime


def _get_model_downloader():
    global model_downloader
    if model_downloader is None:
        from .model_downloader import DriveModelDownloader
        model_downloader = DriveModelDownloader(
            db,
            drive,
            lambda: runtime,
            lambda: llm_runtime,
            emit,
            DATA,
            allow_private_urls=os.environ.get('DRAWING_DOWNLOAD_ALLOW_PRIVATE', '').strip().lower() in {'1', 'true', 'yes'},
        )
    return model_downloader


def _compute_llm_idle_anchor(state, *, now=None):
    cur = float(now if now is not None else time.time())
    ready_at = (state or {}).get('ready_at')
    floor = float(ready_at) if ready_at is not None else float((state or {}).get('last_activity') or (state or {}).get('started_at') or cur)
    candidates = [floor]
    for raw in (
        (state or {}).get('last_activity'),
        getattr(llm_runtime, 'last_activity', None),
    ):
        if raw is None:
            continue
        val = float(raw)
        if floor <= val <= cur + 5.0:
            candidates.append(val)
    return max(candidates)


async def llm_idle_watchdog_tick(*, now=None):
    if llm_runtime is None:
        return False
    state = await llm_runtime.status()
    cfg = llm_runtime.get_config() if hasattr(llm_runtime, 'get_config') else {}
    if state.get('state') != 'ready' or _effective_runtime_mode(state, cfg) == 'persistent':
        return False
    if int(getattr(llm_runtime, '_active_requests', 0) or 0) > 0:
        return False
    try:
        idle_minutes = float(cfg.get('idle_minutes', 60))
    except (TypeError, ValueError):
        idle_minutes = 60.0
    threshold_s = max(1.0, idle_minutes) * 60.0
    cur = float(now if now is not None else time.time())
    last = _compute_llm_idle_anchor(state, now=cur)
    idle_s = cur - last
    if idle_s <= threshold_s:
        return False
    latest_handle = llm_runtime.handle if isinstance(getattr(llm_runtime, 'handle', None), dict) else {}
    latest_state = {**state, **latest_handle}
    if 'last_activity' in state and state.get('last_activity') is not None:
        h_act = latest_handle.get('last_activity')
        s_act = float(state['last_activity'])
        latest_state['last_activity'] = max(s_act, float(h_act)) if h_act is not None else s_act
    latest_cfg = llm_runtime.get_config() if hasattr(llm_runtime, 'get_config') else {}
    if latest_state.get('state') != 'ready' or _effective_runtime_mode(latest_state, latest_cfg) == 'persistent':
        return False
    if int(getattr(llm_runtime, '_active_requests', 0) or 0) > 0:
        return False
    if now is None:
        cur = time.time()
    latest_last = _compute_llm_idle_anchor(latest_state, now=cur)
    idle_s = cur - latest_last
    if idle_s <= threshold_s:
        return False
    idle_min = idle_s / 60.0
    reason = f'大模型空闲超时自动关机（已空闲 {idle_min:.1f} 分钟 > 阈值 {idle_minutes:g} 分钟）'
    log.info('Idle watchdog stopping LLM runtime: %s', reason)
    await llm_runtime.stop(reason=reason, trigger='idle_watchdog', require_ready=True)
    return True


async def idle_watchdog():
    while True:
        try:
            await asyncio.sleep(30)
            await idle_watchdog_tick()
            await llm_idle_watchdog_tick()
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception('Idle watchdog tick failed')


@app.get('/api/llm/presets')
async def llm_presets():
    from .llm_runtime import DEFAULT_LLM_CONFIG, LLM_PRESETS, public_llm_config
    return {'presets': LLM_PRESETS, 'default_config': public_llm_config(DEFAULT_LLM_CONFIG)}


@app.get('/api/llm/runtime')
async def llm_runtime_status():
    return await _get_llm_runtime().status()


@app.get('/api/llm/runtime/gpus')
async def llm_gpu_list(account_id: str | None = None):
    return await _get_llm_runtime().gpus(account_id=account_id)


@app.get('/api/llm/runtime/logs')
async def llm_runtime_logs(lines: int = 120):
    rt = _get_llm_runtime()
    st = await rt.status()
    server_log = ''
    if st.get('endpoint'):
        try:
            server_log = await rt.read_server_logs(lines=lines)
        except Exception:
            server_log = ''
    return {'logs': st.get('logs', []), 'server_log': server_log}


@app.get('/api/llm/metrics')
async def llm_runtime_metrics():
    rt = _get_llm_runtime()
    try:
        status_code, resp_headers, raw_bytes = await rt.proxy_http('GET', '/metrics', timeout=15.0)
        media = (resp_headers.get('content-type') or 'text/plain; version=0.0.4; charset=utf-8').split(';')[0].strip() or 'text/plain'
        return Response(content=raw_bytes, status_code=status_code, media_type=media)
    except AdapterError as exc:
        return _llm_api_error(str(exc), code='llm_metrics_error', status=503)


@app.patch('/api/llm/config')
async def update_llm_config(request: Request):
    body = await request.json()
    try:
        return {'ok': True, 'config': _get_llm_runtime().update_config(body)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.post('/api/llm/runtime/start', status_code=202)
async def start_llm_runtime(request: Request):
    raw = await request.body()
    body = json.loads(raw) if raw else {}
    rt = _get_llm_runtime()
    try:
        accepted = rt.reserve_start(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    spawn(rt.start(body, reserved=True))
    return accepted


@app.post('/api/llm/runtime/stop')
async def stop_llm_runtime():
    return await _get_llm_runtime().stop(reason='手动关机', trigger='manual')


@app.post('/api/llm/runtime/reset')
async def reset_llm_runtime():
    return await _get_llm_runtime().reset()


@app.post('/api/llm/runtime/restart')
async def restart_llm_runtime():
    return await _get_llm_runtime().restart_server()


@app.get('/api/llm/deploy-script')
async def llm_deploy_script(request: Request, preset_id: str | None = None):
    from .llm_runtime import normalize_llm_config, public_llm_config
    rt = _get_llm_runtime()
    cur_cfg = rt.get_config()
    if preset_id:
        try:
            cur_cfg = public_llm_config(normalize_llm_config({'preset_id': preset_id}, rt._config))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    base_url = str(request.base_url).rstrip('/')
    pid = cur_cfg.get('preset_id') or 'custom'
    gpu = cur_cfg.get('gpu') or 'L4'
    ctx = cur_cfg.get('ctx_size') or 32768
    kv = cur_cfg.get('kv_cache_type') or 'q8_0'
    parallel = cur_cfg.get('parallel') or 2
    cli_parts = [
        'python3 ops/deploy_llm.py',
        f'--base-url "{base_url}"',
        f'--preset {pid}',
        f'--gpu {gpu}',
        f'--ctx {ctx}',
        f'--kv {kv}',
        f'--parallel {parallel}',
        '--mode persistent',
        '--auto-retry',
        '--smoke-test',
    ]
    if cur_cfg.get('high_ram'):
        cli_parts.append('--high-ram')
    if cur_cfg.get('hf_endpoint') == 'https://hf-mirror.com':
        cli_parts.append('--hf-mirror')
    sanitized_boot = {
        'engine': cur_cfg.get('engine') or 'llama_cpp',
        'ninfer_profile': cur_cfg.get('ninfer_profile') or 'l4_sm89',
        'repo_id': cur_cfg.get('repo_id'),
        'revision': cur_cfg.get('revision') or None,
        'filename': cur_cfg.get('filename'),
        'aux_filename': cur_cfg.get('aux_filename') or None,
        'mmproj_filename': cur_cfg.get('mmproj_filename') or None,
        'model_alias': cur_cfg.get('model_alias'),
        'ctx_size': ctx,
        'kv_cache_type': kv,
        'parallel': parallel,
        'gpu_layers': cur_cfg.get('gpu_layers', 999),
        'enable_thinking': cur_cfg.get('enable_thinking', True),
        'enable_vision': cur_cfg.get('enable_vision', False),
        'hf_endpoint': cur_cfg.get('hf_endpoint') or None,
        'hf_token': '<YOUR_HF_TOKEN>' if cur_cfg.get('has_hf_token') else None,
        'frp_enabled': bool(cur_cfg.get('frp_enabled')),
        'frp_server_addr': cur_cfg.get('frp_server_addr') or None,
        'frp_server_port': cur_cfg.get('frp_server_port') or 7000,
        'frp_remote_port': cur_cfg.get('frp_remote_port') or 7029,
        'frp_token': '<YOUR_FRP_TOKEN>' if cur_cfg.get('frp_enabled') else None,
    }
    colab_script = (
        '# 在 Colab Jupyter 内核中执行，需先将 colab/llm_bootstrap.py 置于工作目录\n'
        'from colab.llm_bootstrap import bootstrap_llm\n\n'
        f'config = {json.dumps(sanitized_boot, ensure_ascii=False, indent=4)}\n'
        'info = bootstrap_llm(config)\n'
        'print(info)\n'
    )
    return {
        'cli_command': ' '.join(cli_parts),
        'colab_script': colab_script,
        'config': cur_cfg,
    }


@app.get('/api/cu/summary')
async def cu_summary():
    ledger = _get_cu_ledger()
    aid = (settings().get('active_colab_account') or 'default')
    if runtime is not None:
        try:
            await asyncio.wait_for(runtime.quota(), timeout=6)
        except Exception:
            pass
        aid = runtime._effective_account_id()
    return ledger.summary(account_id=aid)


@app.post('/api/cu/reset-totals')
async def reset_cu_totals(request: Request):
    raw = await request.body()
    body = json.loads(raw) if raw else {}
    scope = body.get('scope') if isinstance(body, dict) else None
    try:
        return _get_cu_ledger().reset_totals(scope=scope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get('/api/models')
async def list_models(kind: str = '', q: str = '', favorite: bool = False, status: str = ''):
    rt_handle = getattr(runtime, 'handle', None) if runtime is not None else None
    if isinstance(rt_handle, dict) and rt_handle.get('state') == 'off' and not any(lock.locked() for lock in sync_locks.values()):
        _reset_gpu_model_states(reason='runtime_off_poll', include_syncing=False)
    rows = db.list('models')
    if kind:
        rows = [r for r in rows if r.get('kind') == kind]
    if q:
        rows = [r for r in rows if q.lower() in json.dumps(r, ensure_ascii=False).lower()]
    if favorite:
        rows = [r for r in rows if r.get('favorite')]
    if status:
        rows = [r for r in rows if r.get('status') == status]
    return rows


@app.post('/api/models/scan')
async def scan_models():
    scan_fn = drive.scan
    try:
        sig = inspect.signature(scan_fn)
        if 'init_if_missing' in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            rows = await scan_fn(init_if_missing=True)
        else:
            rows = await scan_fn()
    except (TypeError, ValueError):
        rows = await scan_fn()
    for ghost in db.list('models'):
        if not (ghost.get('drive_file_id') or ghost.get('file_id')) and not ghost.get('name') and not ghost.get('size') and not ghost.get('kind'):
            db.delete('models', ghost['id'])
    existing = {r.get('drive_file_id', r['id']): r for r in db.list('models')}
    rt_state = await runtime.status() if runtime is not None else {}
    rt_ready = rt_state.get('state', rt_state.get('status')) == 'ready'
    rt_ep = rt_state.get('endpoint') or ''
    prev_ep = (db.get('settings', 'main') or {}).get('last_gpu_endpoint') or ''
    same_instance = rt_ready and (not prev_ep or not rt_ep or rt_ep == prev_ep)
    result = []
    for row in rows:
        file_id = row.get('drive_file_id') or row['id']
        old = existing.get(file_id, {})
        row['id'] = old.get('id', file_id)
        row.setdefault('status', 'drive')
        row['modified_time'] = row.get('modified_time') or row.get('modified_at') or row.get('modifiedTime')
        if same_instance and old.get('modified_time') == row.get('modified_time') and old.get('size') == row.get('size'):
            row['status'] = old.get('status', row['status'])
            if old.get('gpu_path') is not None:
                row['gpu_path'] = old.get('gpu_path')
            for keep in ('downloaded_bytes', 'total_bytes', 'download_progress'):
                if old.get(keep) is not None:
                    row[keep] = old[keep]
        else:
            row['status'] = 'drive'
            row['stage'] = 'drive'
            row['gpu_path'] = None
            row['downloaded_bytes'] = 0
            row['download_progress'] = None
        for field in ('favorite', 'tags', 'trigger_words', 'recommended_weight', 'family', 'cover', 'notes', 'defaults'):
            if field in old:
                row[field] = old[field]
        result.append(db.save('models', row))
    emit('models', result)
    return result


@app.get('/api/models/catalog')
async def models_catalog():
    from .model_catalog import get_catalog
    catalog = get_catalog(db.list('models'))
    draw_ready = bool(runtime and getattr(runtime, 'handle', {}).get('state') == 'ready')
    llm_ready = bool(llm_runtime and getattr(llm_runtime, 'handle', {}).get('state') == 'ready')
    return {
        **catalog,
        'active_colab_ready': {'draw_ready': draw_ready, 'llm_ready': llm_ready},
    }


@app.get('/api/models/workflow-missing/{workflow_id}')
async def workflow_missing_models(workflow_id: str):
    from .model_catalog import resolve_workflow_downloads
    if workflows is None:
        raise HTTPException(503, '工作流存储尚未就绪')
    wf = workflows.get(workflow_id)
    if not wf:
        raise HTTPException(404, '工作流不存在')
    return resolve_workflow_downloads(wf, db.list('models'))


@app.get('/api/models/downloads')
async def list_model_downloads():
    return {'jobs': _get_model_downloader().list_jobs()}


@app.post('/api/models/downloads', status_code=202)
async def create_model_download(request: Request):
    from .runtime import AdapterError
    body = await request.json()
    try:
        return await _get_model_downloader().enqueue(body, workflows_store=workflows)
    except (AdapterError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from None


@app.post('/api/models/downloads/{job_id}/cancel')
async def cancel_model_download(job_id: str):
    from .runtime import AdapterError
    try:
        return await _get_model_downloader().cancel(job_id)
    except AdapterError as exc:
        raise HTTPException(404, str(exc)) from None


@app.post('/api/models/downloads/{job_id}/retry', status_code=202)
async def retry_model_download(job_id: str):
    from .runtime import AdapterError
    try:
        return await _get_model_downloader().retry(job_id)
    except AdapterError as exc:
        raise HTTPException(400, str(exc)) from None


@app.delete('/api/models/downloads/{job_id}')
async def delete_model_download(job_id: str):
    from .runtime import AdapterError
    try:
        return _get_model_downloader().delete_job(job_id)
    except AdapterError as exc:
        code = 409 if '运行中' in str(exc) else 404
        raise HTTPException(code, str(exc)) from None


@app.patch('/api/models/{model_id}')
async def update_model(model_id: str, request: Request):
    if not db.get('models', model_id):
        raise HTTPException(404, '模型不存在')
    patch = await request.json()
    patch['id'] = model_id
    return db.save('models', patch)


MODEL_SYNC_CONCURRENCY = 2
sync_locks = {}
sync_tasks = {}
_sync_semaphores = weakref.WeakKeyDictionary()


def _sync_semaphore():
    loop = asyncio.get_running_loop()
    sem = _sync_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(MODEL_SYNC_CONCURRENCY)
        _sync_semaphores[loop] = sem
    return sem


async def sync_model(model_or_id, on_progress=None, *, use_semaphore=False):
    from contextlib import nullcontext
    from .tasks import TaskCancelled
    if isinstance(model_or_id, dict):
        cand_id = model_or_id.get('id')
        existing = db.get('models', cand_id) if cand_id else None
        if existing is None:
            ref_names = {
                v for v in (cand_id, model_or_id.get('comfy_name'), model_or_id.get('filename'), model_or_id.get('name'))
                if v
            }
            if ref_names:
                matches = [
                    m for m in db.list('models')
                    if (m.get('drive_file_id') or m.get('file_id'))
                    and (m.get('id') in ref_names or m.get('filename') in ref_names or m.get('name') in ref_names)
                ]
                existing = matches[0] if matches else None
        row = {**existing, **model_or_id, 'id': existing['id']} if existing else dict(model_or_id)
        if (model_or_id.get('unindexed') and existing is None) or (existing is None and not (row.get('drive_file_id') or row.get('file_id'))):
            hint_kind = row.get('kind') or 'checkpoints'
            hint_name = row.get('filename') or row.get('comfy_name') or row.get('name') or row.get('id') or '未知模型'
            raise RuntimeError(f'模型尚未在 Google Drive 中找到，请先上传至 DrawingStudio/models/{hint_kind}/{hint_name} 后点击「模型 → 扫描新模型」')
    else:
        row = db.get('models', model_or_id)
        if not row:
            raise RuntimeError('模型不在 Drive 索引中，请先扫描')
    model_id = row['id']
    sem = _sync_semaphore() if use_semaphore else None
    lock = sync_locks.setdefault(model_id, asyncio.Lock())
    if sem is not None and sem.locked() and not lock.locked():
        queued_row = db.save('models', {
            'id': model_id, 'status': 'queued_sync', 'stage': 'queued_sync', 'error': None,
            'filename': row.get('filename') or row.get('name'),
            'downloaded_bytes': 0, 'total_bytes': int(row.get('size') or 0), 'download_progress': None,
        })
        emit('models', queued_row)
    guard = sem if sem is not None else nullcontext()
    async with guard:
        # A queued task can observe an already-running manual sync without issuing
        # another GPU job or losing cancellation while waiting for the owner.
        while lock.locked():
            if on_progress:
                value = on_progress(db.get('models', model_id) or row)
                if inspect.isawaitable(value):
                    await value
            await asyncio.sleep(1)
        async with lock:
            async def report(progress):
                _touch_runtime_activity(sync=True)
                saved = db.save('models', {'id': model_id, **progress})
                emit('models', saved)
                if on_progress:
                    value = on_progress(saved)
                    if inspect.isawaitable(value):
                        await value

            try:
                _touch_runtime_activity(sync=True)
                await report({'status': 'downloading', 'stage': 'preparing', 'error': None,
                              'filename': row.get('filename') or row.get('name'),
                              'downloaded_bytes': 0, 'total_bytes': int(row.get('size') or 0),
                              'download_progress': None})
                result = await comfy.sync_model(row, drive, on_progress=report)
                _touch_runtime_activity(sync=True)
                await report({'status': 'ready', 'stage': 'ready',
                              'gpu_path': result.get('path', row.get('path')), 'error': None})
                _invalidate_task_caches()
                return db.get('models', model_id)
            except (asyncio.CancelledError, TaskCancelled):
                saved = db.save('models', {'id': model_id, 'status': 'cancelled', 'stage': 'cancelled',
                                          'error': '模型同步已取消，保留.part；远端job结束前不会重复下载'})
                emit('models', saved)
                raise
            except Exception as exc:
                await report({'status': 'error', 'stage': 'error', 'error': str(exc)})
                raise


def _start_background_sync(model_id):
    row = db.get('models', model_id)
    if not row:
        raise HTTPException(404, '模型不存在')
    existing = sync_tasks.get(model_id)
    if existing and not existing.done():
        return row
    saved = db.save('models', {
        'id': model_id, 'status': 'queued_sync', 'stage': 'queued_sync', 'error': None,
        'filename': row.get('filename') or row.get('name'),
        'downloaded_bytes': 0, 'total_bytes': int(row.get('size') or 0), 'download_progress': None,
    })
    emit('models', saved)

    async def runner():
        try:
            await sync_model(model_id, use_semaphore=True)
        except asyncio.CancelledError:
            cur = db.get('models', model_id)
            if cur and cur.get('status') in {'queued_sync', 'downloading', 'verifying'}:
                cancelled = db.save('models', {
                    'id': model_id, 'status': 'cancelled', 'stage': 'cancelled',
                    'error': '模型同步已取消，保留.part；远端job结束前不会重复下载',
                })
                emit('models', cancelled)
        except Exception:
            pass
        finally:
            if sync_tasks.get(model_id) is asyncio.current_task():
                sync_tasks.pop(model_id, None)

    _touch_runtime_activity(sync=True)
    sync_tasks[model_id] = asyncio.create_task(runner(), name=f'model-sync-{model_id[:8]}')
    return saved


@app.post('/api/models/{model_id}/sync')
async def sync_model_route(model_id: str, wait: bool = False):
    row = db.get('models', model_id)
    if not row:
        raise HTTPException(404, '模型不存在')
    if row.get('kind') == 'llm':
        raise HTTPException(400, 'LLM 模型无需同步到 ComfyUI，请在「大模型」页直接启动以自动加载')
    if runtime is None or (await runtime.status()).get('state') != 'ready':
        raise HTTPException(503, 'GPU/ComfyUI 未就绪，请先开机后再同步模型')
    if wait:
        return await sync_model(model_id, use_semaphore=True)
    return JSONResponse(_start_background_sync(model_id), status_code=202)


@app.post('/api/models/sync-batch')
async def sync_models_batch(request: Request):
    body = await request.json()
    ids = [str(x) for x in (body.get('ids') or []) if x]
    if not ids:
        raise HTTPException(400, '请选择至少 1 个模型进行同步')
    if runtime is None or (await runtime.status()).get('state') != 'ready':
        raise HTTPException(503, 'GPU/ComfyUI 未就绪，请先开机后再同步模型')
    started, skipped, rows = [], [], []
    seen = set()
    for model_id in ids:
        if model_id in seen:
            continue
        seen.add(model_id)
        row = db.get('models', model_id)
        if not row or row.get('kind') == 'llm':
            skipped.append(model_id)
            continue
        rows.append(_start_background_sync(model_id))
        started.append(model_id)
    return JSONResponse({'started': started, 'skipped': skipped, 'concurrency': MODEL_SYNC_CONCURRENCY, 'models': rows}, status_code=202)


@app.post('/api/models/{model_id}/sync/cancel')
async def cancel_model_sync(model_id: str):
    row = db.get('models', model_id)
    if not row:
        raise HTTPException(404, '模型不存在')
    task = sync_tasks.get(model_id)
    if task and not task.done():
        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=3)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
            pass
    cur = db.get('models', model_id) or row
    if cur.get('status') in {'queued_sync', 'downloading', 'verifying'}:
        cur = db.save('models', {
            'id': model_id, 'status': 'cancelled', 'stage': 'cancelled',
            'error': '模型同步已取消，保留.part；远端job结束前不会重复下载',
        })
        emit('models', cur)
    return cur


@app.delete('/api/models/{model_id}/cache')
async def remove_cache(model_id: str):
    model = db.get('models', model_id)
    if not model:
        raise HTTPException(404, '模型不存在')
    await comfy.remove_model(model)
    _invalidate_task_caches()
    return db.save('models', {'id': model_id, 'status': 'drive', 'gpu_path': None})


@app.delete('/api/models/{model_id}')
async def remove_model(model_id: str):
    db.delete('models', model_id)
    return {'ok': True}


@app.get('/api/presets')
async def presets():
    return db.list('presets')


@app.post('/api/presets')
async def save_preset(request: Request):
    return db.save('presets', await request.json())


@app.delete('/api/presets/{preset_id}')
async def remove_preset(preset_id: str):
    return {'ok': db.delete('presets', preset_id)}


@app.get('/api/workflows')
async def list_workflows():
    return workflows.list()


@app.post('/api/workflows/sync-defaults')
async def sync_default_workflows():
    return workflows.sync_bundled(ROOT / 'workflows')


@app.get('/api/seedvr2/catalog')
async def seedvr2_catalog():
    from .workflows import SEEDVR2_MODELS, SEEDVR2_PRESETS
    return {'models': SEEDVR2_MODELS, 'presets': SEEDVR2_PRESETS}


@app.get('/api/workflows/{workflow_id}')
async def get_workflow(workflow_id: str):
    result = workflows.get(workflow_id)
    if not result:
        raise HTTPException(404, '工作流不存在')
    return result


@app.post('/api/workflows')
async def save_workflow(request: Request):
    body = await request.json()
    raw = body.get('workflow') or body.get('prompt') or {}
    info = await comfy.request('GET', '/object_info') if isinstance(raw, dict) and isinstance(raw.get('nodes'), list) else None
    return workflows.save(body, object_info=info)


@app.delete('/api/workflows/{workflow_id}')
async def delete_workflow(workflow_id: str):
    return {'ok': workflows.delete(workflow_id)}


@app.get('/api/tasks')
async def task_list(
    status: str = '',
    kind: str = '',
    model: str = '',
    date: str = '',
    page: int | None = None,
    limit: int | None = None,
    paginated: bool = False,
    include_active: bool = False,
):
    if hasattr(db, 'query_tasks'):
        return db.query_tasks(
            status=status,
            kind=kind,
            model=model,
            date=date,
            page=page,
            limit=limit,
            paginated=paginated,
            include_active=include_active,
        )
    rows = db.list('tasks')
    images = db.ids('gallery') if hasattr(db, 'ids') else {r['id'] for r in db.list('gallery')}
    visible = []
    for row in rows:
        results = [r for r in row.get('results', []) if (r if isinstance(r, str) else r.get('id')) in images]
        if row.get('status') == 'completed' and not results:
            continue
        visible.append({**row, 'results': results})
    return visible


@app.post('/api/tasks', status_code=202)
async def submit_task(request: Request):
    return await tasks.submit(await request.json())


@app.get('/api/tasks/{task_id}')
async def task_status(task_id: str):
    row = db.get('tasks', task_id)
    if not row:
        raise HTTPException(404, '任务不存在')
    return row


@app.post('/api/tasks/{task_id}/cancel')
async def cancel_task(task_id: str):
    return await tasks.cancel(task_id)


@app.post('/api/uploads')
async def upload_image(file: UploadFile = File(...)):
    content = await file.read()
    suffix = Path(file.filename or '').suffix.lower()
    is_video_file = suffix in {'.mp4', '.webm', '.mov', '.mkv'} or (file.content_type or '').startswith('video/')
    if is_video_file:
        if not content:
            raise HTTPException(400, '视频文件为空')
        if suffix not in {'.mp4', '.webm', '.mov', '.mkv'}:
            suffix = '.mp4'
    else:
        from PIL import Image
        try:
            Image.open(io.BytesIO(content)).verify()
        except Exception:
            raise HTTPException(400, '无法读取图片')
        if not suffix:
            suffix = '.png'
    folder = DATA / 'uploads'
    folder.mkdir(exist_ok=True)
    filename = uuid.uuid4().hex + suffix
    path = folder / filename
    path.write_bytes(content)
    return {'id': filename, 'path': filename, 'url': '/api/uploads/' + filename, 'media_type': 'video' if is_video_file else 'image'}


@app.get('/api/uploads/{filename}')
async def uploaded_file(filename: str):
    path = DATA / 'uploads' / Path(filename).name
    if not path.is_file():
        raise HTTPException(404, '图片不存在')
    return FileResponse(path)


@app.get('/api/gallery')
async def list_gallery(
    q: str = '',
    favorite: bool = False,
    album: str = '',
    project: str = '',
    model: str = '',
    lora: str = '',
    media_type: str = '',
    date: str = '',
    tag: str = '',
    order: str = 'desc',
    page: int | None = None,
    limit: int | None = None,
    paginated: bool = False,
    include_workflow: bool = False,
):
    models = db.list('models')
    return gallery.filtered(
        q, favorite, album, model, date, tag,
        order=order, models=models, project=project, media_type=media_type,
        lora=lora, page=page, limit=limit, paginated=paginated, include_workflow=include_workflow,
    )


@app.get('/api/gallery/projects')
async def list_gallery_projects():
    return gallery.list_projects()


@app.post('/api/gallery/projects', status_code=201)
async def create_gallery_project(request: Request):
    body = await request.json()
    return await gallery.create_project((body or {}).get('name', ''))


@app.patch('/api/gallery/projects/{project_name}')
async def rename_gallery_project(project_name: str, request: Request):
    body = await request.json()
    try:
        return await gallery.rename_project(project_name, (body or {}).get('name', ''))
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]) if exc.args else '项目不存在') from None


@app.delete('/api/gallery/projects/{project_name}')
async def delete_gallery_project(project_name: str, unassign: bool = False):
    try:
        return await gallery.delete_project(project_name, unassign=unassign)
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]) if exc.args else '项目不存在') from None


@app.post('/api/gallery/sync')
async def sync_gallery_drive(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    return await gallery.sync_from_drive(project=(body or {}).get('project'))


@app.post('/api/gallery/prune-local')
async def prune_gallery_local():
    return await gallery.prune_local_originals()


@app.post('/api/gallery/import')
async def import_image(request: Request):
    form = await request.form()
    file = form.get('file') or form.get('image')
    if not file:
        raise HTTPException(400, '请选择图片或视频')
    params = json.loads(str(form.get('metadata', '{}')))
    raw_project = form.get('project') if form.get('project') is not None else form.get('album')
    project_name = normalize_project_name(str(raw_project)) if raw_project is not None else None
    if project_name is not None:
        if project_name:
            params['project'] = project_name
        else:
            params.pop('project', None)
    return await gallery.archive('import', await file.read(), file.filename, params, project=project_name)


@app.post('/api/gallery/batch')
async def gallery_batch(request: Request):
    body = await request.json()
    ids = body.get('ids', [])
    action = body.get('action')
    if action == 'download':
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_STORED) as z:
            for image_id in ids:
                row = db.get('gallery', image_id)
                if row:
                    path = await image_path(row)
                    z.write(path, row['filename'])
                    z.writestr(image_id + '.json', json.dumps(row.get('params') or {}, ensure_ascii=False))
        return Response(output.getvalue(), media_type='application/zip', headers={'Content-Disposition': 'attachment; filename="drawing-studio.zip"'})
    if action in {'project', 'album'}:
        target_project = normalize_project_name(body.get('value', ''))
        for image_id in ids:
            try:
                await gallery.move_to_project(image_id, target_project)
            except KeyError:
                continue
        return {'ok': True, 'project': target_project}
    for image_id in ids:
        if action == 'delete':
            await delete_image(image_id)
        elif action in {'tag', 'favorite'}:
            row = db.get('gallery', image_id)
            if row:
                field = 'tags' if action == 'tag' else action
                db.save('gallery', {'id': image_id, field: body.get('value')})
    return {'ok': True}


@app.post('/api/gallery/concat')
async def concat_gallery_videos(request: Request):
    from .video_export import DEFAULT_VIDEO_CRF
    from .workflows import parse_video_crf
    body = await request.json()
    ids = body.get('ids') or []
    if not isinstance(ids, list) or len(ids) < 2:
        raise HTTPException(400, '请按顺序选择至少 2 段视频进行拼接')
    trim = int(body.get('trim_overlap_frames') or 0)
    crf = parse_video_crf(body.get('video_crf'), default=DEFAULT_VIDEO_CRF)
    rows, paths = [], []
    for video_id in ids:
        row = await image_info(video_id)
        if row.get('media_type') != 'video':
            raise HTTPException(400, f'作品 {video_id} 不是视频，无法拼接')
        rows.append(row)
        paths.append(await image_path(row))
    tmp_dir = DATA / 'uploads'
    tmp_dir.mkdir(exist_ok=True)
    tmp_out = tmp_dir / f'concat-{uuid.uuid4().hex}.mp4'
    try:
        await asyncio.to_thread(gallery.concat_videos, paths, tmp_out, trim, crf)
        content = await asyncio.to_thread(tmp_out.read_bytes)
    finally:
        tmp_out.unlink(missing_ok=True)
    first_params = rows[0].get('params') or {}
    if 'project' in body or 'album' in body:
        project_name = normalize_project_name(body.get('project') if 'project' in body else body.get('album'))
    else:
        project_name = record_project(rows[0])
    metadata = {
        'mode': 'concat',
        'workflow': 'h3-concat',
        'workflow_id': 'h3-concat',
        'prompt': body.get('title') or f"拼接视频（{len(rows)} 段 · 裁剪重叠 {trim} 帧）",
        'concat_source_ids': ids,
        'trim_overlap_frames': trim,
        'video_crf': crf,
        'model': first_params.get('model'),
    }
    if project_name:
        metadata['project'] = project_name
    return await gallery.archive('concat', content, f'concat-{len(rows)}clips.mp4', metadata, parent_id=ids[0], project=project_name)


MEDIA_CACHE_HEADERS = {'Cache-Control': 'private, max-age=31536000, immutable'}


def _require_gallery_row(image_id: str):
    row = db.get('gallery', image_id)
    if not row:
        raise HTTPException(404, '作品不存在')
    return row


@app.get('/api/gallery/{image_id}')
async def image_info(image_id: str):
    row = _require_gallery_row(image_id)
    project = record_project(row)
    related = db.gallery_related(image_id, row.get('parent_id')) if hasattr(db, 'gallery_related') else []
    preview_url = row.get('preview_url') or ('/api/gallery/' + image_id + '/preview')
    return {**row, 'project': project, 'album': project, 'preview_url': preview_url, 'related': related}


@app.patch('/api/gallery/{image_id}')
async def update_image(image_id: str, request: Request):
    _require_gallery_row(image_id)
    body = await request.json()
    if 'project' in body or 'album' in body:
        target_project = body['project'] if 'project' in body else body['album']
        try:
            await gallery.move_to_project(image_id, target_project)
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0]) if exc.args else '作品不存在') from None
    updates = {k: v for k, v in body.items() if k in {'favorite', 'tags'}}
    saved = db.save('gallery', {'id': image_id, **updates}) if updates else db.get('gallery', image_id)
    project = record_project(saved)
    return {**saved, 'project': project, 'album': project}


async def image_path(row, *, trim=True):
    if gallery and hasattr(gallery, 'ensure_local_file'):
        try:
            return await gallery.ensure_local_file(row, trim=trim)
        except FileNotFoundError:
            raise HTTPException(404, '原图不可用') from None
    path = Path(row['local_path'])
    if not path.is_file() and row.get('drive_file_id'):
        await drive.download(row['drive_file_id'], path)
    if not path.is_file():
        raise HTTPException(404, '原图不可用')
    return path


@app.get('/api/gallery/{image_id}/download')
async def download_image(image_id: str):
    row = _require_gallery_row(image_id)
    return FileResponse(
        await image_path(row),
        filename=row['filename'],
        media_type=row.get('mime_type') or mimetypes.guess_type(row['filename'])[0],
        headers=MEDIA_CACHE_HEADERS,
    )


@app.get('/api/gallery/{image_id}/media')
async def preview_media(image_id: str):
    row = _require_gallery_row(image_id)
    return FileResponse(
        await image_path(row),
        media_type=row.get('mime_type') or mimetypes.guess_type(row['filename'])[0],
        headers=MEDIA_CACHE_HEADERS,
    )


@app.get('/api/gallery/{image_id}/preview')
async def image_hd_preview(image_id: str):
    row = _require_gallery_row(image_id)
    if row.get('media_type') == 'video':
        return FileResponse(
            await image_path(row),
            media_type=row.get('mime_type') or mimetypes.guess_type(row['filename'])[0],
            headers=MEDIA_CACHE_HEADERS,
        )
    path = DATA / 'previews' / (image_id + '.webp')
    if path.is_file():
        return FileResponse(path, media_type='image/webp', headers=MEDIA_CACHE_HEADERS)
    if gallery and hasattr(gallery, 'ensure_preview'):
        try:
            built = await gallery.ensure_preview(row)
        except FileNotFoundError:
            raise HTTPException(404, '原图不可用') from None
        if built and built.is_file():
            return FileResponse(built, media_type='image/webp', headers=MEDIA_CACHE_HEADERS)
    return FileResponse(await image_path(row), headers=MEDIA_CACHE_HEADERS)


@app.get('/api/gallery/{image_id}/thumbnail')
async def image_thumbnail(image_id: str):
    row = _require_gallery_row(image_id)
    path = DATA / 'thumbnails' / (image_id + '.webp')
    if path.is_file():
        return FileResponse(path, media_type='image/webp', headers=MEDIA_CACHE_HEADERS)
    if gallery and hasattr(gallery, 'ensure_thumbnail'):
        try:
            built = await gallery.ensure_thumbnail(row)
        except FileNotFoundError:
            raise HTTPException(404, '原图不可用') from None
        if built and built.is_file():
            return FileResponse(built, media_type='image/webp', headers=MEDIA_CACHE_HEADERS)
    elif row.get('media_type') == 'video':
        source = await image_path(row, trim=False)
        await asyncio.to_thread(gallery.video_preview, source, path)
        if path.is_file():
            return FileResponse(path, media_type='image/webp', headers=MEDIA_CACHE_HEADERS)
    return FileResponse(await image_path(row), headers=MEDIA_CACHE_HEADERS)


@app.post('/api/gallery/{image_id}/extract-frame')
async def extract_gallery_frame(image_id: str, request: Request):
    row = _require_gallery_row(image_id)
    if row.get('media_type') != 'video':
        raise HTTPException(400, '只有视频作品支持抽帧')
    try:
        body = await request.json()
    except Exception:
        body = {}
    position = (body or {}).get('position', 'last')
    source = await image_path(row)
    folder = DATA / 'uploads'
    folder.mkdir(exist_ok=True)
    filename = f'frame-{image_id[:8]}-{position}-{uuid.uuid4().hex[:8]}.png'
    dest = folder / filename
    await asyncio.to_thread(gallery.extract_frame, source, dest, position)
    return {'id': filename, 'path': filename, 'url': '/api/uploads/' + filename, 'position': position, 'source_video_id': image_id}


@app.post('/api/gallery/{image_id}/archive')
async def retry_archive(image_id: str):
    return await gallery.retry_archive(_require_gallery_row(image_id))


@app.delete('/api/gallery/{image_id}')
async def delete_image(image_id: str):
    row = _require_gallery_row(image_id)
    if row.get('drive_file_id') and drive:
        await drive.trash(row['drive_file_id'])
    if row.get('metadata_file_id') and drive:
        await drive.trash(row['metadata_file_id'])
    if row.get('local_path'):
        Path(row['local_path']).unlink(missing_ok=True)
    (DATA / 'images' / (image_id + '.json')).unlink(missing_ok=True)
    (DATA / 'thumbnails' / (image_id + '.webp')).unlink(missing_ok=True)
    (DATA / 'previews' / (image_id + '.webp')).unlink(missing_ok=True)
    db.delete('gallery', image_id)
    gallery.detach_output(row)
    return {'ok': True}


@app.get('/api/events')
async def events(request: Request):
    queue = asyncio.Queue(maxsize=256)
    async def stream():
        listeners.add(queue)
        try:
            yield ': connected\n\n'
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), 20)
                    yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
                except asyncio.TimeoutError:
                    yield ': heartbeat\n\n'
        finally:
            listeners.discard(queue)
    return StreamingResponse(
        stream(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'},
    )


def _llm_api_error(message, code='llm_not_ready', status=503):
    return JSONResponse({'error': {'message': message, 'type': 'server_error', 'code': code}}, status_code=status)


def _is_qwen4_llm(cfg: dict, handle: dict, model_id: str | None = None) -> bool:
    candidates = (
        model_id,
        cfg.get('preset_id'),
        cfg.get('filename'),
        cfg.get('model_alias'),
        handle.get('model_alias'),
    )
    return any('qwen4' in str(val or '').lower() for val in candidates)


def _is_muse_glimmer_llm(cfg: dict, handle: dict, model_id: str | None = None) -> bool:
    candidates = (
        model_id,
        cfg.get('preset_id'),
        cfg.get('filename'),
        cfg.get('model_alias'),
        handle.get('model_alias'),
    )
    return any('muse' in str(val or '').lower() and 'glimmer' in str(val or '').lower() for val in candidates)


def _enrich_llm_model_item(item: dict, cfg: dict, handle: dict) -> dict:
    out = dict(item or {})
    mid = str(out.get('id') or handle.get('model_alias') or cfg.get('model_alias') or '').strip()
    if mid:
        out['id'] = mid
    out.setdefault('object', 'model')
    out.setdefault('created', int(time.time()))
    out.setdefault('owned_by', 'drawing-studio-llm')

    ready = handle.get('state') == 'ready'
    engine = str(handle.get('engine') or cfg.get('engine') or 'llama_cpp')
    enable_vision = bool(cfg.get('enable_vision'))
    enable_thinking = bool(cfg.get('enable_thinking', True))
    ctx_size = int(handle.get('ctx_size') or cfg.get('ctx_size') or 32768)
    is_qwen4 = _is_qwen4_llm(cfg, handle, mid)
    is_muse = _is_muse_glimmer_llm(cfg, handle, mid)

    if not enable_thinking:
        supported_efforts = ['off']
        default_effort = 'off'
    elif is_muse:
        supported_efforts = ['low', 'medium', 'high', 'xhigh']
        raw_def = str(cfg.get('reasoning_effort') or 'xhigh').strip().lower()
        default_effort = raw_def if raw_def in supported_efforts else 'xhigh'
    elif is_qwen4 or engine == 'ninfer':
        supported_efforts = ['off', 'low', 'high']
        raw_def = str(cfg.get('reasoning_effort') or 'high').strip().lower()
        default_effort = 'high' if raw_def in {'medium', 'med', 'default', 'auto', 'xhigh', 'max', ''} else raw_def
        if default_effort not in supported_efforts:
            default_effort = 'high'
    else:
        supported_efforts = ['off', 'low', 'medium', 'high']
        raw_def = str(cfg.get('reasoning_effort') or 'medium').strip().lower()
        default_effort = raw_def if raw_def in supported_efforts else 'medium'

    caps = dict(out.get('capabilities') or {}) if isinstance(out.get('capabilities'), dict) else {}
    caps.update({
        'streaming': True,
        'tools': True,
        'reasoning': enable_thinking,
        'vision': enable_vision,
    })

    supported_params = list(out.get('supported_parameters') or [])
    base_params = [
        'temperature', 'top_p', 'max_tokens', 'max_completion_tokens',
        'stop', 'stream', 'tools', 'tool_choice', 'response_format', 'structured_outputs',
    ]
    if enable_thinking:
        base_params.extend(['reasoning', 'include_reasoning', 'reasoning_effort'])
    for p in base_params:
        if p not in supported_params:
            supported_params.append(p)

    defaults = {
        'ctx_size': ctx_size,
        'enable_thinking': enable_thinking,
        'enable_vision': enable_vision,
        'reasoning_effort': default_effort,
    }
    if cfg.get('reasoning_budget') is not None:
        defaults['reasoning_budget'] = cfg.get('reasoning_budget')

    out['ready'] = ready
    out['engine'] = engine
    out['context_length'] = ctx_size
    out['capabilities'] = caps
    out['supported_parameters'] = supported_params
    out['supported_reasoning_efforts'] = supported_efforts
    out['defaults'] = defaults
    return out


async def _llm_models_list():
    rt = _get_llm_runtime()
    cfg = rt.get_config()
    handle = rt.handle
    if handle.get('state') == 'ready':
        try:
            status_code, _, raw_bytes = await rt.proxy_http('GET', '/v1/models', timeout=20.0)
            if status_code == 200:
                parsed = json.loads(raw_bytes.decode('utf-8'))
                if isinstance(parsed, dict) and isinstance(parsed.get('data'), list):
                    parsed['data'] = [
                        _enrich_llm_model_item(item, cfg, handle) if isinstance(item, dict) else item
                        for item in parsed['data']
                    ]
                    return parsed
        except Exception:
            pass
    alias = handle.get('model_alias') or cfg.get('model_alias') or 'qwen3.8-27b-uncensored'
    ids = list(handle.get('loaded_models') or []) or [alias]
    now_i = int(time.time())
    return {
        'object': 'list',
        'data': [
            _enrich_llm_model_item({
                'id': mid,
                'object': 'model',
                'created': now_i,
                'owned_by': 'drawing-studio-llm',
            }, cfg, handle)
            for mid in ids
        ],
    }


def _is_unsupported_reasoning_placeholder(text: str) -> bool:
    return text.strip().lower().startswith('reasoning summary is not supported.')


def _sanitize_reasoning_input_item(item: dict, *, engine: str) -> dict | None:
    cleaned = dict(item)
    strip_placeholder = engine == 'ninfer'
    saw_placeholder = False

    def _extract_text(entry) -> str:
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            val = entry.get('text')
            if val is None:
                val = entry.get('content')
            return '' if val is None else str(val)
        return ''

    summary_items = []
    raw_summary = cleaned.get('summary')
    if isinstance(raw_summary, list):
        for s_item in raw_summary:
            txt = _extract_text(s_item)
            if strip_placeholder and _is_unsupported_reasoning_placeholder(txt):
                saw_placeholder = True
                continue
            if isinstance(s_item, dict):
                summary_items.append(dict(s_item))
            elif txt:
                summary_items.append({'type': 'summary_text', 'text': txt})
    elif isinstance(raw_summary, str):
        if strip_placeholder and _is_unsupported_reasoning_placeholder(raw_summary):
            saw_placeholder = True
        elif raw_summary:
            summary_items.append({'type': 'summary_text', 'text': raw_summary})

    content_items = []
    raw_content = cleaned.get('content')
    if isinstance(raw_content, list):
        for c_item in raw_content:
            txt = _extract_text(c_item)
            if strip_placeholder and _is_unsupported_reasoning_placeholder(txt):
                saw_placeholder = True
                continue
            if txt or (isinstance(c_item, dict) and 'text' in c_item):
                entry = dict(c_item) if isinstance(c_item, dict) else {}
                entry['type'] = 'reasoning_text'
                entry['text'] = txt
                content_items.append(entry)
    elif isinstance(raw_content, str):
        if strip_placeholder and _is_unsupported_reasoning_placeholder(raw_content):
            saw_placeholder = True
        elif raw_content:
            content_items.append({'type': 'reasoning_text', 'text': raw_content})
    elif isinstance(raw_content, dict):
        txt = _extract_text(raw_content)
        if strip_placeholder and _is_unsupported_reasoning_placeholder(txt):
            saw_placeholder = True
        elif txt or 'text' in raw_content:
            entry = dict(raw_content)
            entry['type'] = 'reasoning_text'
            entry['text'] = txt
            content_items.append(entry)
    elif isinstance(cleaned.get('text'), str):
        txt = cleaned['text']
        if strip_placeholder and _is_unsupported_reasoning_placeholder(txt):
            saw_placeholder = True
        elif txt:
            content_items.append({'type': 'reasoning_text', 'text': txt})

    if not content_items and summary_items:
        for s_item in summary_items:
            txt = _extract_text(s_item)
            if txt:
                content_items.append({'type': 'reasoning_text', 'text': txt})

    if strip_placeholder and saw_placeholder and not content_items and not summary_items:
        return None

    cleaned['content'] = content_items
    cleaned['summary'] = summary_items
    return cleaned


def _normalize_llm_proxy_payload(target_path: str, body: dict, cfg: dict, handle: dict) -> dict:
    norm = copy.deepcopy(body)
    loaded = [str(m).strip() for m in (handle.get('loaded_models') or []) if str(m or '').strip()]
    active_alias = str(handle.get('model_alias') or cfg.get('model_alias') or (loaded[0] if loaded else '')).strip()
    if active_alias and len(loaded) <= 1:
        known = set(loaded) | {active_alias}
        req_model = str(norm.get('model') or '').strip()
        if not req_model or req_model not in known:
            norm['model'] = active_alias

    enable_thinking = bool(cfg.get('enable_thinking', True))
    engine = str(handle.get('engine') or cfg.get('engine') or 'llama_cpp')
    is_qwen4 = _is_qwen4_llm(cfg, handle, str(norm.get('model') or active_alias or ''))
    is_muse = _is_muse_glimmer_llm(cfg, handle, str(norm.get('model') or active_alias or ''))

    def _normalize_effort(val):
        if not isinstance(val, str):
            return 'off' if not enable_thinking else val
        raw = val.strip().lower()
        if not enable_thinking:
            return 'none' if raw == 'none' else 'off'
        if is_muse:
            return raw if raw in {'low', 'medium', 'high', 'xhigh'} else ('medium' if raw in {'med', 'default', 'auto'} else 'low' if raw in {'minimal', 'off', 'none'} else 'xhigh')
        if is_qwen4 or engine == 'ninfer':
            if raw in {'medium', 'med', 'default', 'auto', 'xhigh', 'max'}:
                return 'high'
            if raw == 'minimal':
                return 'low'
        return raw

    if 'reasoning_effort' in norm:
        norm['reasoning_effort'] = _normalize_effort(norm.get('reasoning_effort'))
    elif (
        engine == 'ninfer'
        and 'reasoning' not in norm
        and isinstance(norm.get('chat_template_kwargs'), dict)
        and norm['chat_template_kwargs'].get('enable_thinking') is False
    ):
        # Ensure ninfer-serve deterministically disables thinking tokens for Raft voice dictation refinement
        norm['reasoning_effort'] = 'none' if is_muse else 'off'
    if isinstance(norm.get('reasoning'), dict):
        if 'effort' in norm['reasoning']:
            norm['reasoning']['effort'] = _normalize_effort(norm['reasoning'].get('effort'))

    if target_path in {'/v1/responses', '/v1/responses/input_tokens'}:
        if engine == 'ninfer' and isinstance(norm.get('reasoning'), dict):
            norm['reasoning'].pop('summary', None)
            if not norm['reasoning']:
                norm.pop('reasoning', None)
        if isinstance(norm.get('input'), list):
            cleaned_input = []
            for item in norm['input']:
                if isinstance(item, dict) and item.get('type') == 'reasoning':
                    sanitized = _sanitize_reasoning_input_item(item, engine=engine)
                    if sanitized is not None:
                        cleaned_input.append(sanitized)
                else:
                    cleaned_input.append(item)
            norm['input'] = cleaned_input

    return norm


def _model_not_found_response(model_id: str):
    return JSONResponse(
        {
            'error': {
                'message': f"The model '{model_id}' does not exist",
                'type': 'invalid_request_error',
                'param': 'model',
                'code': 'model_not_found',
            }
        },
        status_code=404,
    )


async def _llm_proxy_request(target_path: str, request: Request):
    from .runtime import AdapterError
    rt = _get_llm_runtime()
    if rt.handle.get('state') != 'ready':
        return _llm_api_error('大模型服务未就绪，请先在「大模型」页启动 GPU', code='llm_not_ready', status=503)
    try:
        body = await request.json()
    except Exception:
        return api_error('请求体必须是有效的 JSON', 'invalid_json', 400)
    if not isinstance(body, dict):
        return api_error('请求体必须是 JSON 对象', 'invalid_json', 400)

    body = _normalize_llm_proxy_payload(target_path, body, rt.get_config(), rt.handle)

    try:
        if bool(body.get('stream')):
            status_code, content_type, byte_iter = await rt.open_stream('POST', target_path, payload=body, timeout=600.0)
            media = (content_type or 'text/event-stream').split(';')[0].strip() or 'text/event-stream'
            return StreamingResponse(
                byte_iter,
                status_code=status_code,
                media_type=media,
                headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'},
            )
        status_code, resp_headers, raw_bytes = await rt.proxy_http('POST', target_path, payload=body, timeout=300.0)
        media = (resp_headers.get('content-type') or 'application/json').split(';')[0].strip() or 'application/json'
        return Response(content=raw_bytes, status_code=status_code, media_type=media)
    except AdapterError as exc:
        return _llm_api_error(str(exc), code='llm_proxy_error', status=503)


@app.get('/api/llm/v1/models')
async def llm_openai_models():
    return await _llm_models_list()


@app.get('/api/llm/v1/models/{model_id:path}')
async def llm_openai_model_detail(model_id: str):
    models_payload = await _llm_models_list()
    for item in models_payload.get('data') or []:
        if isinstance(item, dict) and item.get('id') == model_id:
            return item
    return _model_not_found_response(model_id)


@app.get('/v1/models')
async def openai_models():
    now_i = int(time.time())
    data = [{'id': r['id'], 'object': 'model', 'created': now_i, 'owned_by': 'drawing-studio'} for r in db.list('models') if r.get('kind') in {'checkpoint', 'checkpoints'}]
    seen = {item['id'] for item in data}
    try:
        llm_list = await _llm_models_list()
        for item in llm_list.get('data') or []:
            mid = item.get('id')
            if mid and mid not in seen:
                seen.add(mid)
                data.append(item)
    except Exception:
        pass
    return {'object': 'list', 'data': data}


@app.get('/v1/models/{model_id:path}')
async def openai_model_detail(model_id: str):
    models_payload = await openai_models()
    for item in models_payload.get('data') or []:
        if isinstance(item, dict) and item.get('id') == model_id:
            return item
    return _model_not_found_response(model_id)


for _openai_target_path in (
    '/v1/chat/completions',
    '/v1/completions',
    '/v1/embeddings',
    '/v1/responses',
    '/v1/responses/input_tokens',
):
    def _make_llm_proxy_handler(_path: str):
        async def _handler(request: Request):
            return await _llm_proxy_request(_path, request)
        return _handler

    _endpoint_handler = _make_llm_proxy_handler(_openai_target_path)
    app.add_api_route(_openai_target_path, _endpoint_handler, methods=['POST'])
    app.add_api_route('/api/llm' + _openai_target_path, _endpoint_handler, methods=['POST'])


ASR_SIDECAR_PORT = 8782
ASR_MAX_SEGMENT_MS = 25000
ASR_PARTIAL_INTERVAL_SEC = 1.35
ASR_FALLBACK_WINDOW_BYTES = 16000 * 2 * 16  # ~16s at 16 kHz mono pcm_s16le
LOCAL_ASR_CONNECT_TIMEOUT = 1.2
COLAB_ASR_FINAL_TIMEOUT_WITH_FALLBACK = 6.5
COLAB_ASR_PARTIAL_TIMEOUT_WITH_FALLBACK = 3.5
COLAB_ASR_OPUS_COMPRESS_MIN_BYTES = 32000  # >=1.0s @ 16kHz PCM16 -> 10x smaller over WAN UDP
_local_asr_client = None
_local_asr_client_key = None


async def _encode_pcm16_to_ogg_opus(pcm_bytes: bytes, sample_rate: int) -> bytes | None:
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        return None
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_bin,
            '-hide_banner', '-loglevel', 'error', '-threads', '2',
            '-f', 's16le', '-ar', str(sample_rate), '-ac', '1', '-i', 'pipe:0',
            '-c:a', 'libopus', '-b:a', '24k', '-vbr', 'on',
            '-application', 'voip', '-compression_level', '0',
            '-f', 'ogg', 'pipe:1',
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await asyncio.wait_for(proc.communicate(pcm_bytes), timeout=3.0)
        if proc.returncode == 0 and out:
            return out
    except Exception:
        return None
    return None
_ISO_TO_QWEN_ASR_LANG = {
    'yue': 'Cantonese',
    'ja': 'Japanese',
    'ko': 'Korean',
    'fr': 'French',
    'de': 'German',
    'es': 'Spanish',
    'ru': 'Russian',
    'pt': 'Portuguese',
    'it': 'Italian',
    'ar': 'Arabic',
}


def _downmix_pcm16le_to_mono(pcm_bytes: bytes, channels: int) -> bytes:
    if channels <= 1:
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        return pcm_bytes[:usable] if usable > 0 else b''
    frame_width = 2 * channels
    usable = len(pcm_bytes) - (len(pcm_bytes) % frame_width)
    if usable <= 0:
        return b''
    samples = array.array('h')
    samples.frombytes(pcm_bytes[:usable])
    if sys.byteorder != 'little':
        samples.byteswap()
    mono = array.array(
        'h',
        (sum(samples[idx:idx + channels]) // channels for idx in range(0, len(samples), channels)),
    )
    if sys.byteorder != 'little':
        mono.byteswap()
    return mono.tobytes()


def _pcm16le_rms_and_peak(frame_bytes: bytes) -> tuple[float, int]:
    sample_count = len(frame_bytes) // 2
    if sample_count <= 0:
        return 0.0, 0
    samples = array.array('h')
    samples.frombytes(frame_bytes[:sample_count * 2])
    if sys.byteorder != 'little':
        samples.byteswap()
    sq_sum = 0
    peak = 0
    for val in samples:
        mag = -val if val < 0 else val
        if mag > peak:
            peak = mag
        sq_sum += val * val
    return math.sqrt(sq_sum / sample_count), peak


def _resolve_qwen_asr_language(language_hints) -> str | None:
    if not isinstance(language_hints, list) or not language_hints:
        return None
    tags = []
    for raw_tag in language_hints:
        if isinstance(raw_tag, str) and raw_tag.strip():
            sub = raw_tag.strip().split('-', 1)[0].split('_', 1)[0].lower()
            if sub and sub not in tags:
                tags.append(sub)
    if not tags or set(tags) <= {'zh', 'en'}:
        # Auto-detect preserves bilingual Chinese + English technical code-switching
        return None
    if len(tags) == 1:
        return _ISO_TO_QWEN_ASR_LANG.get(tags[0])
    return None


def _resolve_local_asr_endpoint() -> tuple[str | None, str]:
    explicit_url = (os.environ.get('DRAWING_LOCAL_ASR_URL') or '').strip().rstrip('/')
    if explicit_url:
        return None, explicit_url
    raw_uds = os.environ.get('DRAWING_LOCAL_ASR_UDS')
    if raw_uds is not None:
        uds_candidates = [raw_uds.strip()] if raw_uds.strip() else []
    else:
        uds_candidates = [str(DATA / 'local-asr.sock')]
    for cand in uds_candidates:
        try:
            if stat.S_ISSOCK(os.stat(cand).st_mode):
                return cand, 'http://local-asr'
        except OSError:
            continue
    return None, ''


async def _request_local_asr(
    method: str,
    path: str,
    *,
    payload: dict | None = None,
    timeout_s: float = 15.0,
) -> tuple[int, dict] | None:
    global _local_asr_client, _local_asr_client_key
    import httpx

    uds_path, base_url = _resolve_local_asr_endpoint()
    if not base_url:
        return None
    loop = asyncio.get_running_loop()
    cache_key = (id(loop), uds_path, base_url)
    if (
        _local_asr_client is None
        or getattr(_local_asr_client, 'is_closed', False)
        or _local_asr_client_key != cache_key
    ):
        if _local_asr_client is not None and not getattr(_local_asr_client, 'is_closed', False):
            try:
                await _local_asr_client.aclose()
            except Exception:
                pass
        transport = httpx.AsyncHTTPTransport(uds=uds_path) if uds_path else None
        _local_asr_client = httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0),
        )
        _local_asr_client_key = cache_key

    req_timeout = httpx.Timeout(float(timeout_s), connect=LOCAL_ASR_CONNECT_TIMEOUT)
    try:
        resp = await _local_asr_client.request(
            method.upper(),
            base_url + path,
            json=payload,
            timeout=req_timeout,
        )
        parsed = resp.json() if resp.content else {}
        return resp.status_code, (parsed if isinstance(parsed, dict) else {'ok': False})
    except Exception:
        bad_client = _local_asr_client
        _local_asr_client = None
        _local_asr_client_key = None
        if bad_client is not None and not getattr(bad_client, 'is_closed', False):
            try:
                await bad_client.aclose()
            except Exception:
                pass
        raise


def _asr_prefers_local() -> bool:
    mode = (os.environ.get('DRAWING_ASR_PRIMARY') or 'local').strip().lower()
    return mode != 'colab'


@app.get('/api/asr/health')
async def asr_sidecar_health():
    from .runtime import AdapterError
    rt = _get_llm_runtime()
    prefer_local = _asr_prefers_local()
    colab_error = None
    local_error = None

    async def _probe_local():
        nonlocal local_error
        try:
            res = await _request_local_asr('GET', '/health', timeout_s=3.0)
        except Exception as exc:
            local_error = str(exc)
            return None
        if res is None:
            return None
        code, payload = res
        if code == 200 and payload.get('ok'):
            return payload
        local_error = payload.get('error') or f'HTTP {code}'
        return None

    async def _probe_colab():
        nonlocal colab_error
        if not await rt.ensure_ready():
            return None
        try:
            status_code, _, raw_bytes = await rt.proxy_http('GET', '/health', timeout=4.5, port=ASR_SIDECAR_PORT)
            payload = json.loads(raw_bytes.decode('utf-8')) if raw_bytes else {'ok': False}
            if status_code == 200 and isinstance(payload, dict) and payload.get('ok'):
                return payload
            colab_error = payload.get('error') or f'HTTP {status_code}'
        except (AdapterError, ValueError, TimeoutError) as exc:
            colab_error = str(exc)
        return None

    if prefer_local:
        local_ok = await _probe_local()
        if local_ok is not None:
            return JSONResponse(
                {
                    **local_ok,
                    'tier': 'local-cpu-primary',
                    'colab_state': rt.handle.get('state'),
                },
                status_code=200,
            )
        colab_ok = await _probe_colab()
        if colab_ok is not None:
            return JSONResponse(
                {
                    **colab_ok,
                    'tier': 'colab-gpu-fallback',
                    'local_error': local_error,
                },
                status_code=200,
            )
    else:
        colab_ok = await _probe_colab()
        if colab_ok is not None:
            return JSONResponse({**colab_ok, 'tier': 'colab-gpu'}, status_code=200)
        local_ok = await _probe_local()
        if local_ok is not None:
            return JSONResponse(
                {
                    **local_ok,
                    'tier': 'local-cpu-fallback',
                    'colab_state': rt.handle.get('state'),
                    'colab_error': colab_error,
                },
                status_code=200,
            )

    if colab_error or local_error:
        return JSONResponse(
            {'ok': False, 'status': 'asr_unreachable', 'error': colab_error or local_error},
            status_code=503,
        )
    return JSONResponse(
        {'ok': False, 'status': 'llm_not_ready', 'message': 'Colab GPU 运行时未就绪且本地 ASR 未启用'},
        status_code=503,
    )


@app.websocket('/api/asr/soniox/ws')
async def soniox_asr_websocket(websocket: WebSocket):
    from .runtime import AdapterError
    try:
        identity = auth.check(websocket)
    except HTTPException:
        await websocket.close(code=4401)
        return
    if identity == 'session' and not _is_same_origin_websocket(websocket):
        await websocket.close(code=4403)
        return

    await websocket.accept()
    rt_warm = _get_llm_runtime()
    if (
        rt_warm is not None
        and rt_warm.handle.get('state') == 'ready'
        and len(rt_warm._proxy_idle) < 2
        and 'proxy_http' not in rt_warm.__dict__
    ):
        rt_warm._schedule_prewarm()
    send_lock = asyncio.Lock()
    seq_counter = 0

    def next_seq() -> int:
        nonlocal seq_counter
        seq_counter += 1
        return seq_counter

    async def send_json_frame(frame_obj: dict) -> bool:
        try:
            async with send_lock:
                await websocket.send_text(json.dumps(frame_obj, ensure_ascii=False))
            return True
        except (WebSocketDisconnect, RuntimeError):
            return False

    # 1) Wait for start config JSON (allowing warm preconnect sockets to sit idle indefinitely)
    start_cfg = None
    try:
        while start_cfg is None:
            incoming = await websocket.receive()
            msg_type = incoming.get('type')
            if msg_type == 'websocket.disconnect':
                return
            text_frame = incoming.get('text')
            if text_frame is None:
                continue
            if text_frame == '':
                await send_json_frame({'seq': next_seq(), 'tokens': [], 'finished': True})
                return
            try:
                parsed_msg = json.loads(text_frame)
            except ValueError:
                await send_json_frame({
                    'error_code': 400,
                    'error_type': 'invalid_request',
                    'error_message': 'Invalid start JSON',
                })
                await websocket.close(code=1008)
                return
            if not isinstance(parsed_msg, dict):
                continue
            if parsed_msg.get('type') == 'ping':
                await send_json_frame({'type': 'pong', 'id': parsed_msg.get('id')})
                continue
            start_cfg = parsed_msg
    except WebSocketDisconnect:
        return

    rt = _get_llm_runtime()
    prefer_local = _asr_prefers_local()
    has_local_endpoint = bool(_resolve_local_asr_endpoint()[1])
    colab_ready = (False if (prefer_local and has_local_endpoint) else await rt.ensure_ready())
    if not has_local_endpoint and not colab_ready:
        await send_json_frame({
            'error_code': 503,
            'error_type': 'service_unavailable',
            'error_message': 'Neither local ASR nor Colab GPU runtime is ready',
        })
        await websocket.close(code=1011)
        return

    try:
        sample_rate = int(start_cfg.get('sample_rate') or 16000)
    except (TypeError, ValueError):
        sample_rate = 16000
    sample_rate = max(8000, min(48000, sample_rate))
    try:
        num_channels = int(start_cfg.get('num_channels') or 1)
    except (TypeError, ValueError):
        num_channels = 1
    num_channels = max(1, min(8, num_channels))
    endpoint_detection = start_cfg.get('enable_endpoint_detection') is not False
    try:
        endpoint_delay_ms = int(start_cfg.get('max_endpoint_delay_ms') or 1000)
    except (TypeError, ValueError):
        endpoint_delay_ms = 1000
    endpoint_delay_ms = max(400, min(3000, endpoint_delay_ms))
    asr_language = _resolve_qwen_asr_language(start_cfg.get('language_hints'))

    frame_ms = 20
    frame_samples = max(160, (sample_rate * frame_ms) // 1000)
    mono_frame_bytes = frame_samples * 2
    raw_input_align = 2 * num_channels

    clause_silence_ms = min(endpoint_delay_ms, 880)
    job_queue: asyncio.Queue = asyncio.Queue()
    finished_event = asyncio.Event()
    committed_utterances: set[int] = set()
    last_partial_bytes_by_seg: dict[int, int] = {}
    utterance_index = 1
    pending_commit_jobs = 0
    finish_requested = False
    partial_task: asyncio.Task | None = None
    colab_failed_in_session = False
    local_failed_in_session = False

    def _partial_interval_for_ms(buffered_ms: int) -> float:
        if buffered_ms < 4000:
            return ASR_PARTIAL_INTERVAL_SEC
        if buffered_ms < 8000:
            return max(ASR_PARTIAL_INTERVAL_SEC, 1.85)
        return max(ASR_PARTIAL_INTERVAL_SEC, 2.40)

    async def _transcribe_via_colab(
        pcm_payload: bytes,
        *,
        pcm_body_getter,
        timeout_s: float,
        is_partial: bool,
        has_backup: bool,
    ) -> str:
        colab_budget = (
            min(timeout_s, COLAB_ASR_PARTIAL_TIMEOUT_WITH_FALLBACK if is_partial else COLAB_ASR_FINAL_TIMEOUT_WITH_FALLBACK)
            if has_backup
            else timeout_s
        )
        colab_body = None
        if len(pcm_payload) >= COLAB_ASR_OPUS_COMPRESS_MIN_BYTES and 'proxy_http' not in rt.__dict__:
            opus_blob = await _encode_pcm16_to_ogg_opus(pcm_payload, sample_rate)
            if opus_blob:
                colab_body = {
                    'opus_b64': base64.b64encode(opus_blob).decode('ascii'),
                    'sample_rate': sample_rate,
                    'language': asr_language,
                }
        if colab_body is None:
            colab_body = pcm_body_getter()
        status_code, _, raw_resp = await asyncio.wait_for(
            rt.proxy_http(
                'POST',
                '/transcribe',
                payload=colab_body,
                timeout=colab_budget,
                port=ASR_SIDECAR_PORT,
            ),
            timeout=colab_budget + 1.0,
        )
        resp_obj = json.loads(raw_resp.decode('utf-8')) if raw_resp else {}
        if status_code != 200 or not resp_obj.get('ok'):
            err_detail = resp_obj.get('error') or f'HTTP {status_code}'
            raise AdapterError(f'Colab ASR error: {err_detail}')
        return str(resp_obj.get('text') or '').strip()

    async def _transcribe_via_local(
        pcm_payload: bytes,
        *,
        pcm_body_getter,
        timeout_s: float,
        is_partial: bool,
    ) -> str:
        req_payload = dict(pcm_body_getter())
        if is_partial:
            # Never slice a short tail window: transcribe the full current uncommitted segment
            # with non-blocking `is_partial: True` so `@holtjs/live` activePartial never erases earlier words.
            req_payload['is_partial'] = True
        local_res = await _request_local_asr('POST', '/transcribe', payload=req_payload, timeout_s=timeout_s)
        if local_res is None:
            raise AdapterError('Local ASR endpoint not configured')
        local_code, local_obj = local_res
        if local_code != 200 or not local_obj.get('ok'):
            err_detail = local_obj.get('error') or f'HTTP {local_code}'
            raise AdapterError(f'Local ASR error: {err_detail}')
        if is_partial and local_obj.get('skipped_busy'):
            return ''
        return str(local_obj.get('text') or '').strip()

    async def transcribe_pcm_segment(
        pcm_payload: bytes,
        *,
        timeout_s: float = 25.0,
        is_partial: bool = False,
    ) -> str:
        nonlocal colab_failed_in_session, local_failed_in_session
        if len(pcm_payload) < mono_frame_bytes * 2:
            return ''
        pcm_req_body = None

        def _get_pcm_req_body() -> dict:
            nonlocal pcm_req_body
            if pcm_req_body is None:
                pcm_req_body = {
                    'pcm_b64': base64.b64encode(pcm_payload).decode('ascii'),
                    'sample_rate': sample_rate,
                    'language': asr_language,
                }
            return pcm_req_body

        local_available = not local_failed_in_session and bool(_resolve_local_asr_endpoint()[1])

        if prefer_local and local_available:
            try:
                return await _transcribe_via_local(
                    pcm_payload,
                    pcm_body_getter=_get_pcm_req_body,
                    timeout_s=timeout_s,
                    is_partial=is_partial,
                )
            except Exception as exc:
                local_failed_in_session = True
                log.warning('Local 270kp ASR failed (%s); failing over to Colab ASR', exc)
                if colab_failed_in_session or not await rt.ensure_ready():
                    if isinstance(exc, AdapterError):
                        raise
                    raise AdapterError(f'Local ASR failed and Colab unavailable: {exc}') from None
                return await _transcribe_via_colab(
                    pcm_payload,
                    pcm_body_getter=_get_pcm_req_body,
                    timeout_s=timeout_s,
                    is_partial=is_partial,
                    has_backup=False,
                )

        if not colab_failed_in_session and await rt.ensure_ready():
            try:
                return await _transcribe_via_colab(
                    pcm_payload,
                    pcm_body_getter=_get_pcm_req_body,
                    timeout_s=timeout_s,
                    is_partial=is_partial,
                    has_backup=local_available,
                )
            except Exception as exc:
                if not local_available:
                    if isinstance(exc, AdapterError):
                        raise
                    raise AdapterError(f'Colab ASR unreachable: {exc}') from None
                colab_failed_in_session = True
                log.warning('Colab ASR failed (%s); failing over to local 270kp Qwen3-ASR', exc)

        if not local_available:
            raise AdapterError('Neither local ASR nor Colab ASR is available')
        return await _transcribe_via_local(
            pcm_payload,
            pcm_body_getter=_get_pcm_req_body,
            timeout_s=timeout_s,
            is_partial=is_partial,
        )

    async def _run_partial_preview(seg_idx: int, pcm_payload: bytes):
        if (
            finish_requested
            or pending_commit_jobs > 0
            or not job_queue.empty()
            or seg_idx in committed_utterances
            or seg_idx != utterance_index
        ):
            return
        try:
            partial_text = await transcribe_pcm_segment(pcm_payload, timeout_s=8.0, is_partial=True)
        except (Exception, asyncio.CancelledError) as exc:
            log.debug('ASR partial preview skipped: %s', exc)
            return
        prev_bytes = last_partial_bytes_by_seg.get(seg_idx, 0)
        if (
            partial_text
            and not finish_requested
            and pending_commit_jobs == 0
            and job_queue.empty()
            and seg_idx not in committed_utterances
            and seg_idx == utterance_index
            and len(pcm_payload) >= prev_bytes
        ):
            last_partial_bytes_by_seg[seg_idx] = len(pcm_payload)
            await send_json_frame({
                'seq': next_seq(),
                'tokens': [{'text': partial_text, 'is_final': False}],
            })

    def maybe_launch_partial(seg_idx: int, full_segment_pcm: bytes):
        nonlocal partial_task
        if finish_requested or pending_commit_jobs > 0 or not job_queue.empty():
            return
        if partial_task is not None and not partial_task.done():
            return
        direct_ready = hasattr(rt, '_direct_wg_peer_ip') and bool(rt._direct_wg_peer_ip(ASR_SIDECAR_PORT))
        local_only = (
            (prefer_local and not local_failed_in_session and has_local_endpoint)
            or colab_failed_in_session
            or rt.handle.get('state') != 'ready'
        )
        if not direct_ready and not local_only and 'proxy_http' not in rt.__dict__ and not rt._proxy_idle:
            rt._schedule_prewarm()
            return
        partial_task = asyncio.create_task(_run_partial_preview(seg_idx, full_segment_pcm))

    def _enqueue_commit_segment(segment_pcm: bytes):
        nonlocal utterance_index, committed_count, pending_commit_jobs
        seg_id = utterance_index
        utterance_index += 1
        committed_count += 1
        committed_utterances.add(seg_id)
        pending_commit_jobs += 1
        job_queue.put_nowait(('COMMIT', seg_id, segment_pcm))

    async def transcription_worker():
        nonlocal pending_commit_jobs
        try:
            while True:
                kind, seg_idx, pcm_payload = await job_queue.get()
                if kind == 'STOP':
                    return
                if kind == 'COMMIT':
                    committed_utterances.add(seg_idx)
                    try:
                        final_text = await transcribe_pcm_segment(pcm_payload)
                        if final_text:
                            await send_json_frame({
                                'seq': next_seq(),
                                'tokens': [
                                    {'text': final_text, 'is_final': True},
                                    {'text': '<end>', 'is_final': True},
                                ],
                            })
                    except Exception as exc:
                        await send_json_frame({
                            'error_code': 503,
                            'error_type': 'upstream_error',
                            'error_message': str(exc)[:160],
                        })
                        finished_event.set()
                        return
                    finally:
                        pending_commit_jobs = max(0, pending_commit_jobs - 1)
                    continue

                if kind == 'FINISH':
                    committed_utterances.add(seg_idx)
                    try:
                        tail_text = await transcribe_pcm_segment(pcm_payload) if pcm_payload else ''
                    except Exception as exc:
                        await send_json_frame({
                            'error_code': 503,
                            'error_type': 'upstream_error',
                            'error_message': str(exc)[:160],
                        })
                        finished_event.set()
                        return
                    tokens = [{'text': tail_text, 'is_final': True}] if tail_text else []
                    await send_json_frame({
                        'seq': next_seq(),
                        'tokens': tokens,
                        'finished': True,
                    })
                    finished_event.set()
                    return
        except asyncio.CancelledError:
            return

    worker_task = asyncio.create_task(transcription_worker())

    # Sample-count VAD & hold-to-talk buffers
    raw_carry = bytearray()
    mono_carry = bytearray()
    preroll_frames = collections.deque(maxlen=15)  # 300 ms pre-roll
    onset_flags = collections.deque(maxlen=6)      # 120 ms onset window
    noise_floor = 85.0
    in_speech = False
    speech_buf = bytearray()
    speech_total_ms = 0
    speech_voiced_ms = 0
    trailing_silence_ms = 0
    committed_count = 0
    last_partial_wall = 0.0

    fallback_buf = bytearray()
    fallback_peak = 0
    fallback_voiced_ms = 0
    hold_buf = bytearray()
    hold_peak = 0
    hold_ms = 0
    hold_voiced_ms = 0
    hold_trailing_silence_ms = 0
    hold_noise_floor = 85.0

    def _reset_fallback_window():
        nonlocal fallback_peak, fallback_voiced_ms
        fallback_buf.clear()
        fallback_peak = 0
        fallback_voiced_ms = 0

    def process_mono_frame(frame: bytes):
        nonlocal noise_floor, in_speech, speech_total_ms, speech_voiced_ms
        nonlocal trailing_silence_ms, last_partial_wall
        nonlocal fallback_peak, fallback_voiced_ms
        nonlocal hold_peak, hold_ms, hold_voiced_ms, hold_trailing_silence_ms, hold_noise_floor

        rms, peak = _pcm16le_rms_and_peak(frame)
        hard_cap_ms = min(ASR_MAX_SEGMENT_MS, 12000)

        if not endpoint_detection:
            hold_thresh = max(200.0, hold_noise_floor * 2.6)
            hold_voiced = rms >= hold_thresh or peak >= 1400
            if not hold_voiced and hold_voiced_ms == 0:
                hold_noise_floor = max(40.0, min(320.0, hold_noise_floor * 0.98 + rms * 0.02))
            hold_buf.extend(frame)
            if peak > hold_peak:
                hold_peak = peak
            hold_ms += frame_ms
            if hold_voiced:
                hold_voiced_ms += frame_ms
                hold_trailing_silence_ms = 0
            else:
                hold_trailing_silence_ms += frame_ms
            now_wall = time.monotonic()
            if (
                not finish_requested
                and hold_ms >= 700
                and hold_voiced_ms >= 180
                and now_wall - last_partial_wall >= _partial_interval_for_ms(hold_ms)
                and pending_commit_jobs == 0
                and job_queue.empty()
            ):
                last_partial_wall = now_wall
                maybe_launch_partial(utterance_index, bytes(hold_buf))

            breath_commit = hold_ms >= 6400 and hold_voiced_ms >= 400 and hold_trailing_silence_ms >= 320
            cap_commit = hold_ms >= hard_cap_ms and hold_voiced_ms >= 140
            if breath_commit or cap_commit:
                segment = bytes(hold_buf)
                hold_buf.clear()
                hold_peak = 0
                hold_ms = 0
                hold_voiced_ms = 0
                hold_trailing_silence_ms = 0
                last_partial_wall = now_wall
                _enqueue_commit_segment(segment)
            elif hold_ms >= hard_cap_ms and hold_voiced_ms == 0:
                keep_silent = sample_rate * 2
                if len(hold_buf) > keep_silent:
                    del hold_buf[:len(hold_buf) - keep_silent]
                hold_ms = 1000
                hold_peak = 0
            return

        threshold = max(200.0, noise_floor * 2.6)
        voiced = rms >= threshold or peak >= 1400

        if not in_speech:
            fb_cap = ASR_FALLBACK_WINDOW_BYTES if committed_count == 0 else (sample_rate * 2 * 4)
            fallback_buf.extend(frame)
            if len(fallback_buf) > fb_cap:
                del fallback_buf[:len(fallback_buf) - fb_cap]
            if peak > fallback_peak:
                fallback_peak = peak
            if voiced:
                fallback_voiced_ms += frame_ms
            preroll_frames.append(frame)
            onset_flags.append(1 if voiced else 0)
            if not voiced:
                noise_floor = max(40.0, min(320.0, noise_floor * 0.98 + rms * 0.02))
            if sum(onset_flags) >= 3:
                in_speech = True
                speech_buf.clear()
                for pre_f in preroll_frames:
                    speech_buf.extend(pre_f)
                preroll_frames.clear()
                onset_flags.clear()
                _reset_fallback_window()
                speech_total_ms = len(speech_buf) // mono_frame_bytes * frame_ms
                speech_voiced_ms = 60
                trailing_silence_ms = 0
                last_partial_wall = time.monotonic()
            return

        speech_buf.extend(frame)
        speech_total_ms += frame_ms
        if voiced:
            speech_voiced_ms += frame_ms
            trailing_silence_ms = 0
        else:
            trailing_silence_ms += frame_ms

        now_wall = time.monotonic()
        if (
            not finish_requested
            and speech_voiced_ms >= 260
            and speech_total_ms >= 640
            and trailing_silence_ms < clause_silence_ms
            and now_wall - last_partial_wall >= _partial_interval_for_ms(speech_total_ms)
            and pending_commit_jobs == 0
            and job_queue.empty()
        ):
            last_partial_wall = now_wall
            maybe_launch_partial(utterance_index, bytes(speech_buf))

        clause_end = trailing_silence_ms >= clause_silence_ms and speech_voiced_ms >= 160
        breath_end = speech_total_ms >= 6400 and trailing_silence_ms >= 320 and speech_voiced_ms >= 400
        cap_end = speech_total_ms >= hard_cap_ms and speech_voiced_ms >= 160
        if clause_end or breath_end or cap_end:
            segment = bytes(speech_buf)
            speech_buf.clear()
            in_speech = False
            speech_total_ms = 0
            speech_voiced_ms = 0
            trailing_silence_ms = 0
            _reset_fallback_window()
            last_partial_wall = now_wall
            _enqueue_commit_segment(segment)

    def ingest_pcm_chunk(raw_chunk: bytes):
        if not raw_chunk:
            return
        raw_carry.extend(raw_chunk)
        usable = len(raw_carry) - (len(raw_carry) % raw_input_align)
        if usable <= 0:
            return
        aligned = bytes(raw_carry[:usable])
        del raw_carry[:usable]
        mono_bytes = _downmix_pcm16le_to_mono(aligned, num_channels)
        mono_carry.extend(mono_bytes)
        while len(mono_carry) >= mono_frame_bytes:
            frame = bytes(mono_carry[:mono_frame_bytes])
            del mono_carry[:mono_frame_bytes]
            process_mono_frame(frame)

    def flush_remaining_for_finish() -> bytes:
        if len(raw_carry) >= raw_input_align:
            usable = len(raw_carry) - (len(raw_carry) % raw_input_align)
            mono_carry.extend(_downmix_pcm16le_to_mono(bytes(raw_carry[:usable]), num_channels))
            raw_carry.clear()
        if len(mono_carry) >= 2:
            even = len(mono_carry) - (len(mono_carry) % 2)
            tail = bytes(mono_carry[:even])
            mono_carry.clear()
            if not endpoint_detection:
                hold_buf.extend(tail)
            elif in_speech:
                speech_buf.extend(tail)
            else:
                fallback_buf.extend(tail)

        if not endpoint_detection:
            if hold_peak >= 80 and len(hold_buf) >= mono_frame_bytes * 4:
                return bytes(hold_buf)
            return b''
        if in_speech and speech_voiced_ms >= 80 and len(speech_buf) >= mono_frame_bytes * 4:
            return bytes(speech_buf)
        if committed_count == 0 and fallback_peak >= 120 and len(fallback_buf) >= mono_frame_bytes * 4:
            return bytes(fallback_buf)
        if committed_count > 0 and fallback_voiced_ms >= 40 and fallback_peak >= 750 and len(fallback_buf) >= mono_frame_bytes * 4:
            return bytes(fallback_buf)
        return b''

    try:
        while not finished_event.is_set():
            recv_task = asyncio.create_task(websocket.receive())
            done_wait = asyncio.create_task(finished_event.wait())
            done_set, pending_set = await asyncio.wait(
                {recv_task, done_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p_task in pending_set:
                p_task.cancel()
            await asyncio.gather(*pending_set, return_exceptions=True)

            if done_wait in done_set and finished_event.is_set():
                break

            incoming = recv_task.result()
            msg_type = incoming.get('type')
            if msg_type == 'websocket.disconnect':
                break

            binary_frame = incoming.get('bytes')
            if binary_frame is not None:
                if not finish_requested:
                    ingest_pcm_chunk(binary_frame)
                continue

            text_frame = incoming.get('text')
            if text_frame is None:
                continue
            if text_frame == '':
                if not finish_requested:
                    finish_requested = True
                    remaining_pcm = flush_remaining_for_finish()
                    seg_id = utterance_index
                    utterance_index += 1
                    job_queue.put_nowait(('FINISH', seg_id, remaining_pcm))
                continue

            try:
                ctrl_msg = json.loads(text_frame)
            except ValueError:
                continue
            if isinstance(ctrl_msg, dict) and ctrl_msg.get('type') == 'ping':
                await send_json_frame({'type': 'pong', 'id': ctrl_msg.get('id')})
    except WebSocketDisconnect:
        pass
    finally:
        if not worker_task.done():
            job_queue.put_nowait(('STOP', 0, b''))
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        try:
            await websocket.close(code=1000)
        except Exception:
            pass
        if partial_task is not None and not partial_task.done():
            _, pend_p = await asyncio.wait({partial_task}, timeout=2.0)
            for p_t in pend_p:
                p_t.cancel()
            if pend_p:
                await asyncio.gather(*pend_p, return_exceptions=True)


def api_error(message, code, status):
    return JSONResponse({'error': {'message': message, 'type': 'invalid_request_error', 'code': code}}, status_code=status)


async def image_generation(body, request):
    if (await runtime.status()).get('state') != 'ready':
        return api_error('GPU 离线，请在机器页开机并等待就绪', 'gpu_not_ready', 503)
    params = dict(body.get('comfy') or {})
    params.update({k: body[k] for k in ('model', 'prompt', 'n', 'size') if k in body})
    for k in ('input_image', 'mask', 'mode', 'project', 'album'):
        if body.get(k):
            params[k] = body[k]
    task = await tasks.submit(params)
    while task['status'] in {'queued', 'running'}:
        await asyncio.sleep(1)
        task = db.get('tasks', task['id'])
    if task['status'] != 'completed':
        return api_error(task.get('error') or task['status'], 'generation_failed', 500)
    data = []
    for result in task.get('results', []):
        row = db.get('gallery', result if isinstance(result, str) else result['id'])
        path = await image_path(row)
        # URL responses retain the same authentication as the private gallery.
        if body.get('response_format') == 'url':
            data.append({'url': str(request.base_url).rstrip('/') + row['url']})
        else:
            data.append({'b64_json': base64.b64encode(path.read_bytes()).decode()})
    return {'created': int(time.time()), 'data': data}


@app.post('/v1/images/generations')
async def openai_generate(request: Request):
    return await image_generation(await request.json(), request)


@app.post('/v1/images/edits')
async def openai_edit(request: Request):
    if 'application/json' in request.headers.get('content-type', ''):
        body = await request.json()
    else:
        form = await request.form()
        body = {k: str(v) for k, v in form.items() if not hasattr(v, 'read')}
        body['comfy'] = json.loads(body.get('comfy', '{}'))
        file = form.get('image') or form.get('image[]')
        if not file:
            return api_error('缺少 image', 'missing_image', 400)
        body['input_image'] = (await upload_image(file))['path']
        mask = form.get('mask')
        if mask:
            body['mask'] = (await upload_image(mask))['path']
        if 'n' in body:
            body['n'] = int(body['n'])
    body['mode'] = 'inpaint' if body.get('mask') else 'img2img'
    return await image_generation(body, request)


@app.api_route('/comfy/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'])
async def comfy_proxy(path: str, request: Request):
    _touch_runtime_activity()
    res = await comfy.proxy(path, request)
    _touch_runtime_activity()
    return res


def _is_same_origin_websocket(websocket: WebSocket) -> bool:
    origin = (websocket.headers.get('origin') or '').strip()
    if not origin:
        return False
    parsed = urlsplit(origin)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return False
    origin_host = parsed.netloc.lower()
    candidates = set()
    for raw in (websocket.headers.get('x-forwarded-host'), websocket.headers.get('host'), websocket.url.netloc):
        if raw:
            val = raw.split(',')[0].strip().lower()
            if val:
                candidates.add(val)
    return origin_host in candidates


@app.websocket('/comfy/ws')
async def comfy_websocket(websocket: WebSocket):
    try:
        identity = auth.check(websocket)
    except HTTPException:
        await websocket.close(code=4401)
        return
    if identity == 'session' and not _is_same_origin_websocket(websocket):
        await websocket.close(code=4403)
        return
    _touch_runtime_activity()
    await comfy.websocket_proxy(websocket)


DIST = Path(os.environ.get('DRAWING_WEB_DIST', str(ROOT / 'web' / 'dist')))
if DIST.is_dir():
    from starlette.middleware.base import BaseHTTPMiddleware
    class NoCacheStaticMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            response = await call_next(request)
            if request.url.path.startswith('/assets/') or request.url.path in {'/', '/index.html'}:
                response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
                response.headers['Pragma'] = 'no-cache'
                response.headers['Expires'] = '0'
            return response
    app.add_middleware(NoCacheStaticMiddleware)
    app.mount('/', StaticFiles(directory=DIST, html=True), name='web')
