"""Screen annotated recovery candidates using fixed NumPy retrieval only."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import _bootstrap  # noqa: F401

from campus_rag.config import ROOT, load_settings
from campus_rag.evaluation import normalize_excerpt
from campus_rag.index import HybridIndex
from campus_rag.rag.retrieval_control import ranking_question
from campus_rag.rag.service import RAGService
from campus_rag.runs import append_run, run_manifest
from campus_rag.tools.temporal import matches_period, question_periods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/eval/incremental/delivery_candidates.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings()
    cases = json.loads(args.input.read_text(encoding='utf-8'))['cases']
    index = HybridIndex.load(settings.index_dir, settings.embedding_model, settings.reranker_model,
                             settings.database_path, dense_backend='numpy')
    limits = (settings.bm25_top_k, settings.dense_top_k, settings.fusion_top_k, settings.rerank_top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.manifest.json').write_text(
        json.dumps(run_manifest(settings, args.input), ensure_ascii=False, indent=2), encoding='utf-8')
    args.output.write_text('', encoding='utf-8')
    with closing(sqlite3.connect(settings.database_path.resolve().as_uri()+'?mode=ro', uri=True)) as connection:
        keys = dict(connection.execute('SELECT doc_id, content_key FROM ingestion_state'))
        service = RAGService(settings, index, None, connection)
        for case in cases:
            question, targets = case['question'], case['required_evidence']
            periods = question_periods(question)

            def retrieve(query, source_titles=()):
                items = index.search(query, *limits, time_range=periods, source_titles=source_titles)
                return [item for item in items if matches_period(item.title, item.published_at, periods)]

            def coverage(items):
                service.last_diagnostics = {}
                prepared = service._text_evidence(question, items, ranking_query=ranking_question(question)) if items else []
                return [i for i, target in enumerate(targets) if any(
                    keys.get(item.doc_id) == target['content_key']
                    and normalize_excerpt(target['excerpt']) in normalize_excerpt(item.text)
                    for item in [*items, *prepared])]

            initial = retrieve(question)
            before = coverage(initial)
            if case['candidate_group'] == 'rewrite':
                reference = case['reference_query']
                if question_periods(reference) != periods:
                    raise ValueError(f"{case['id']} reference query changed the time constraints")
                control = retrieve(reference)
                focus = []
            else:
                initial_keys = {keys.get(item.doc_id) for item in initial}
                focus = [target['title'] for target in targets if target['content_key'] not in initial_keys]
                extra = retrieve(case['reference_query'], focus) if focus else []
                control = list({item.evidence_id:item for item in [*initial, *extra]}.values())
            after = coverage(control)
            eligible = len(before) < len(targets) == len(after)
            if case['candidate_group'] == 'partial':
                eligible = eligible and bool(before and focus)
            append_run(args.output, {'id':case['id'], 'candidate_group':case['candidate_group'],
                                     'initial_anchors':before, 'reference_anchors':after,
                                     'target_count':len(targets), 'focus':focus, 'eligible':eligible,
                                     'initial_ids':[item.evidence_id for item in initial],
                                     'reference_ids':[item.evidence_id for item in control]})
            print(case['id'], eligible, flush=True)


if __name__ == '__main__':
    main()
