from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import json
import platform


def json_data(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def append_run(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, default=str) + '\n')


def file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def run_manifest(settings, input_path=None, *, include_models=True):
    files = [settings.database_path, settings.index_dir / 'records.jsonl',
             settings.index_dir / 'vectors.npy']
    if settings.dense_backend == 'faiss':
        files.extend(settings.index_dir / name for name in ('dense.faiss', 'dense.faiss.json'))
    if input_path is not None:
        files.append(input_path)
    if include_models:
        for directory in (settings.embedding_model, settings.reranker_model,
                          settings.generator_model, settings.planner_adapter_path):
            if directory and directory.is_dir():
                files.extend(path for path in sorted(directory.iterdir()) if path.is_file() and
                             path.suffix in {'.json', '.safetensors', '.bin', '.txt', '.model'})
    versions = {}
    for package in ('torch', 'transformers', 'sentence-transformers', 'langgraph',
                    'peft', 'numpy', 'faiss-cpu', 'fastapi', 'uvicorn', 'mcp', 'pydantic'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return {'python': platform.python_version(), 'versions': versions,
            'settings': json_data(asdict(settings)),
            'sha256': {str(path): file_sha256(path) for path in files}}
