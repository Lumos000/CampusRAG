from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any
from uuid import uuid4

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from campus_rag.config import load_settings
from campus_rag.index import HybridIndex
from campus_rag.rag import RAGService
from campus_rag.rag.planner import parse_plan
from campus_rag.runs import file_sha256, json_data
from campus_rag.tools.temporal import matches_period, question_periods


class KnowledgeTools:
    def __init__(self, service, resource_version, version_reader):
        self.service = service
        self.resource_version = resource_version
        self.version_reader = version_reader
        self.contexts = {}

    def _verify(self):
        if self.version_reader() != self.resource_version:
            self.contexts.clear()
            raise ValueError('绑定资源已变化，请重启 MCP 服务后重新检索')

    def _context(self, context_id):
        self._verify()
        if context_id not in self.contexts:
            raise ValueError('上下文无效或已移除，请重新检索')
        return self.contexts[context_id]

    def search_knowledge(self, question: str) -> dict:
        """为公开资料问题检索证据，并建立只读计算上下文。"""
        if not question.strip() or len(question) > 8000:
            raise ValueError('问题应为 1 至 8,000 字符')
        self._verify()
        settings = self.service.settings
        periods = question_periods(question)
        evidence = self.service.index.search(question, settings.bm25_top_k, settings.dense_top_k,
                                             settings.fusion_top_k, settings.rerank_top_k, time_range=periods)
        evidence = [item for item in evidence if matches_period(item.title, item.published_at, periods)]
        self.service.last_diagnostics = {}
        prepared = self.service.prepare_evidence(question, periods, evidence)
        self._verify()
        context_id = uuid4().hex
        if len(self.contexts) == 16:
            del self.contexts[next(iter(self.contexts))]
        self.contexts[context_id] = deepcopy({**prepared, 'question':question, 'periods':periods,
                                             'resource_version':self.resource_version})
        return json_data({'context_id':context_id, 'periods':periods,
                          'schema':prepared['schema'], 'evidence':[asdict(item) for item in prepared['evidence']],
                          'facts':[{k:v for k,v in fact.items() if k != 'evidence'}
                                   for fact in prepared['facts'].values()],
                          'allowed_table_ids':prepared['allowed_ids'],
                          'resource_version':self.resource_version['sha256']})

    def get_evidence(self, context_id: str, evidence_id: str) -> dict:
        """返回指定快照中的证据原文和来源。"""
        snapshot = self._context(context_id)
        for item in snapshot['evidence']:
            if item.evidence_id == evidence_id:
                return asdict(item)
        raise ValueError('证据不属于指定上下文')

    def calculate(self, context_id: str, plan: dict) -> dict:
        """校验并执行绑定上下文中的结构化计划。"""
        snapshot = self._context(context_id)
        # Scope and facts are server-owned. Parsed steps still pass all executor constraints.
        if set(plan) - {'table_id', 'steps', 'output'} or not isinstance(plan.get('steps'), list):
            raise ValueError('计划只接受 table_id、steps 和 output')
        query_plan = parse_plan(json.dumps(plan, ensure_ascii=False), require_final=True)
        if query_plan.table_id is not None and query_plan.table_id not in snapshot['allowed_ids']:
            raise ValueError('表格不属于指定上下文')
        if any('fact_id' in step and step['fact_id'] not in snapshot['facts'] for step in query_plan.steps):
            raise ValueError('正文事实不属于指定上下文')
        query_plan.time_range = list(snapshot['periods'])
        result = self.service.structured.execute_steps(
            query_plan, list(snapshot['allowed_ids']), snapshot['question'], deepcopy(snapshot['facts']))
        self._verify()
        return json_data(asdict(result))


def version_reader(settings, connection):
    paths = [settings.database_path, settings.index_dir / 'records.jsonl',
             settings.index_dir / 'vectors.npy']
    paths.extend(Path(str(settings.database_path) + suffix) for suffix in ('-wal', '-journal'))
    if settings.dense_backend == 'faiss':
        paths.extend(settings.index_dir / name for name in ('dense.faiss', 'dense.faiss.json'))

    def read():
        hashes = {}
        for path in paths:
            try:
                hashes[path.name] = file_sha256(path)
            except FileNotFoundError:
                hashes[path.name] = None
        return {'sha256':hashes, 'data_version':connection.execute('PRAGMA data_version').fetchone()[0]}
    return read


def main():
    parser = argparse.ArgumentParser(description='CampusRAG stdio MCP 服务')
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false')
    settings = load_settings(args.config)
    with closing(sqlite3.connect(settings.database_path.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        read_version = version_reader(settings, connection)
        version = read_version()
        with redirect_stdout(sys.stderr):
            index = HybridIndex.load(settings.index_dir, settings.embedding_model, settings.reranker_model,
                                     settings.database_path, dense_backend=settings.dense_backend, device='cpu')
            tools = KnowledgeTools(RAGService(settings, index, None, connection), version, read_version)
        tools._verify()
        server = MCPServer('CampusRAG')

        # Async handlers run to completion on the stdio loop. The SDK's sync
        # handlers use worker threads, which cannot use this SQLite connection.
        @server.tool(structured_output=True)
        async def search_knowledge(question: str) -> dict[str, Any]:
            """为校园公开资料检索证据并建立计算上下文。"""
            try:
                return tools.search_knowledge(question)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc

        @server.tool(structured_output=True)
        async def get_evidence(context_id: str, evidence_id: str) -> dict[str, Any]:
            """读取指定快照中的证据。"""
            try:
                return tools.get_evidence(context_id, evidence_id)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc

        @server.tool(structured_output=True)
        async def calculate(context_id: str, plan: dict) -> dict[str, Any]:
            """按指定快照校验并执行有限步骤的结构化计划。"""
            try:
                return tools.calculate(context_id, plan)
            except (TypeError, ValueError) as exc:
                raise ToolError(str(exc)) from exc

        server.run(transport='stdio')


if __name__ == '__main__':
    main()
