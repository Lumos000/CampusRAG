from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import _bootstrap  # noqa: F401

from campus_rag.config import ROOT, load_settings
from campus_rag.evaluation import average_metrics, retrieval_metrics, retrieval_parameters
from campus_rag.index import HybridIndex
from campus_rag.runs import run_manifest
from campus_rag.tools.temporal import matches_period, question_periods


def main() -> None:
    parser = argparse.ArgumentParser(description='按文档与分块计算 Hit@K、已标注证据 Recall@K 和 MRR@20')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/eval/college_dataset_v3/cases.json',
                        help='JSON cases 或 JSONL，支持文档内容键、文档 ID 和分块 ID')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / '.tmp' / 'retrieval-report.json')
    parser.add_argument('--modes', nargs='+', choices=['bm25','dense','hybrid','rerank'],
                        default=['bm25','dense','hybrid','rerank'])
    args = parser.parse_args()
    settings = load_settings(args.config)
    contents = args.dataset.read_text(encoding='utf-8-sig')
    cases = ([json.loads(line) for line in contents.splitlines() if line.strip()]
             if args.dataset.suffix == '.jsonl' else json.loads(contents)['cases'])
    if not cases:
        parser.error('题集不能为空')
    parameters = retrieval_parameters(settings)
    index = HybridIndex.load(settings.index_dir, settings.embedding_model,
                             settings.reranker_model if 'rerank' in args.modes else None,
                             settings.database_path, dense_backend=settings.dense_backend,
                             use_dense=any(mode != 'bm25' for mode in args.modes))
    keys = {}
    if any(case.get('relevant_content_keys') for case in cases):
        with closing(sqlite3.connect(settings.database_path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
            keys = dict(conn.execute('SELECT doc_id, content_key FROM ingestion_state'))
    rows = []
    for number, case in enumerate(cases, 1):
        question = case['question']
        periods = question_periods(question)
        for mode in args.modes:
            start = perf_counter()
            evidence = index.search(question, **parameters, mode=mode)
            elapsed = perf_counter() - start
            ranked_sources = [keys.get(item.doc_id) or str(item.doc_id) for item in evidence]
            sources = case.get('relevant_content_keys', [])
            doc_ids = case.get('relevant_doc_ids', [])
            allowed_sources = case.get('allowed_source_urls')
            rows.append({'case_id':case.get('id', number), 'question':question, 'mode':mode, 'seconds':elapsed,
                         'document':retrieval_metrics(ranked_sources, sources) if sources else
                            retrieval_metrics([str(item.doc_id) for item in evidence], map(str, doc_ids)),
                         'chunk':retrieval_metrics([item.evidence_id for item in evidence],
                            map(str, case.get('relevant_chunk_ids', case.get('relevant_ids', [])))),
                         'period_violations':sum(not matches_period(item.title,item.published_at,periods)
                                                 for item in evidence),
                         'source_violations':None if allowed_sources is None else
                             sum(item.source_url not in allowed_sources for item in evidence),
                         'evidence':[asdict(item) for item in evidence]})
    summary = {}
    for mode in args.modes:
        selected = [row for row in rows if row['mode'] == mode]
        summary[mode] = {level:average_metrics([row[level] for row in selected]) for level in ('document','chunk')}
        summary[mode]['period_violations'] = sum(row['period_violations'] for row in selected)
        summary[mode]['source_violations'] = sum(row['source_violations'] or 0 for row in selected)
        summary[mode]['source_constraint_cases'] = sum(row['source_violations'] is not None for row in selected)
    report = {'manifest':run_manifest(settings, args.dataset), 'parameters':parameters,
              'note':'Recall 仅针对已标注证据。文档指标将返回的分块按首次文档出现去重。评测窗口为 20；在线问答使用配置中的 rerank_top_k。',
              'metrics':summary, 'cases':rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
