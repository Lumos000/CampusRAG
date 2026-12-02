from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from campus_rag.config import load_settings
from campus_rag.database import Repository
from campus_rag.index.hybrid import build_faiss, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description='为指定数据库构建检索索引')
    parser.add_argument('--config', type=Path, help='指定数据库和索引配置')
    parser.add_argument('--faiss-only', action='store_true', help='复用现有记录和向量构建 FAISS 派生索引')
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.faiss_only:
        build_faiss(settings.index_dir)
        print('FAISS 派生索引构建完成。')
        return
    with Repository(settings.database_path) as repository:
        repository.initialize()
        records = [dict(row) for row in repository.index_records()]
    if not records:
        raise SystemExit("数据库中没有可索引的分块，请先导入资料。")
    build_index(records, settings.index_dir, settings.embedding_model, dense_backend=settings.dense_backend)
    print(f"索引构建完成：{len(records)} 条记录。")


if __name__ == "__main__":
    main()
