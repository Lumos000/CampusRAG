from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
import os
import sqlite3
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from campus_rag.config import ROOT, load_settings
from campus_rag.index import HybridIndex
from campus_rag.memory import RunStore
from campus_rag.rag import RAGService
from campus_rag.rag.generator import TransformersGenerator
from campus_rag.runs import json_data


class AskRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')


def load_service(settings):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false')
    index = HybridIndex.load(settings.index_dir, settings.embedding_model, settings.reranker_model,
                             settings.database_path, dense_backend=settings.dense_backend)
    generator = TransformersGenerator(settings.generator_model, settings.max_context_tokens,
                                      planner_adapter_path=settings.planner_adapter_path)
    connection = sqlite3.connect(settings.database_path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        return RAGService(settings, index, generator, connection), connection
    except BaseException:
        connection.close()
        raise


def create_app(settings=None, runtime_path=None):
    settings = settings or load_settings()
    runtime_path = Path(runtime_path or ROOT / '.tmp' / 'campus-rag-runtime.db').resolve()
    knowledge_path = settings.database_path.resolve()
    if runtime_path == knowledge_path or (
            runtime_path.is_file() and knowledge_path.is_file() and runtime_path.samefile(knowledge_path)):
        raise ValueError('运行数据库必须与知识库分开')
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='campus-rag') as executor:
            app.state.executor = executor
            loop = asyncio.get_running_loop()

            def open_runtime():
                service, connection = load_service(settings)
                try:
                    return service, connection, RunStore(runtime_path)
                except BaseException:
                    connection.close()
                    raise

            service, connection, store = await loop.run_in_executor(executor, open_runtime)
            app.state.service, app.state.store = service, store
            app.state.ready = True
            try:
                yield
            finally:
                app.state.ready = False
                def close_runtime():
                    store.connection.close()
                    connection.close()
                await loop.run_in_executor(executor, close_runtime)

    app = FastAPI(title='CampusRAG', lifespan=lifespan)
    app.state.ready = False
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1'])

    @app.middleware('http')
    async def same_origin(request: Request, call_next):
        origin = request.headers.get('origin')
        if origin and origin != f'{request.url.scheme}://{request.url.netloc}':
            return JSONResponse({'detail':'请从本地演示页发起请求'}, status_code=403)
        return await call_next(request)

    async def submit(operation):
        if not app.state.ready:
            raise HTTPException(503, '模型与知识库正在准备')
        if not lock.acquire(blocking=False):
            raise HTTPException(409, '本地服务正在处理另一请求')
        try:
            future = app.state.executor.submit(operation, app.state.store)
        except BaseException:
            lock.release()
            raise
        future.add_done_callback(lambda _: lock.release())
        try:
            return await asyncio.shield(asyncio.wrap_future(future))
        except KeyError as exc:
            raise HTTPException(404, '会话或执行记录不存在') from exc

    @app.get('/', include_in_schema=False)
    async def demo():
        return FileResponse(Path(__file__).with_name('demo.html'), media_type='text/html',
                            headers={'Content-Security-Policy':
                                "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; "
                                "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})

    @app.get('/demo.js', include_in_schema=False)
    async def demo_script():
        return FileResponse(Path(__file__).with_name('demo.js'), media_type='application/javascript',
                            headers={'X-Content-Type-Options': 'nosniff'})

    @app.get('/health')
    async def health():
        return {'ready':app.state.ready, 'busy':lock.locked()}

    @app.post('/v1/ask')
    async def ask(body: AskRequest):
        def answer(store):
            history = store.history(body.session_id) if body.session_id else None
            service = app.state.service
            try:
                result = service.answer(body.question, history=history)
            except Exception:
                summary = json_data(service.run_summary())
                store.save(summary, body.session_id)
                return JSONResponse({'detail':'问答执行异常', 'request_id':summary['request_id']}, status_code=500)
            summary = json_data(service.run_summary())
            response = json_data({**asdict(result), 'status':summary['status'],
                                  'request_id':summary['request_id'], 'seconds':summary['seconds'],
                                  'retrieval_rounds':len(summary['retrievals']),
                                  'model_calls':len(summary['model_calls'])})
            store.save(summary, body.session_id, body.question, response)
            return response
        return await submit(answer)

    @app.post('/v1/sessions', status_code=201)
    async def create_session():
        return await submit(RunStore.create_session)

    @app.get('/v1/sessions')
    async def list_sessions():
        return await submit(RunStore.sessions)

    @app.get('/v1/sessions/{session_id}')
    async def get_session(session_id: str):
        return {'id':session_id, 'history':await submit(lambda store: store.history(session_id))}

    @app.delete('/v1/sessions/{session_id}', status_code=204)
    async def delete_session(session_id: str):
        await submit(lambda store: store.delete_session(session_id))

    @app.get('/v1/runs/{request_id}')
    async def get_run(request_id: str):
        return await submit(lambda store: store.run(request_id))

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description='启动本机 CampusRAG 演示服务')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--runtime-db', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(load_settings(args.config), args.runtime_db),
                host='127.0.0.1', port=args.port, workers=1)


if __name__ == '__main__':
    main()
