"""Paired local-model runs for the optional retrieval changes, with per-case evidence."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter

import _bootstrap  # noqa: F401

from campus_rag.config import ROOT, load_settings
from campus_rag.evaluation import BAD_CASES, normalize_excerpt as anchor
from campus_rag.index import HybridIndex
from campus_rag.index.hybrid import load_faiss
from campus_rag.rag.generator import TransformersGenerator
from campus_rag.rag.service import RAGService
from campus_rag.runs import append_run, json_data, run_manifest


def measure_coverage(case, run, records, keys):
    required = case.get('required_evidence', [])
    checkpoints = [list(round_info['evidence_ids']) for round_info in run['retrievals']]
    if run['evidence_check']:
        for items, check in zip(checkpoints, run['evidence_check']):
            items.extend(check['prepared_ids'])
    checkpoints.append(run['retrieved'])
    covered = []
    known = set()
    for ids in checkpoints:
        known.update(ids)
        evidence = [records[i] for i in sorted(known) if i in records]
        covered.append([index for index, source in enumerate(required)
                        if any(keys.get(item['doc_id']) == source['content_key']
                               and anchor(source['excerpt']) in anchor(item['text']) for item in evidence)])
    return {'required':len(required), 'covered_after_each_round':covered[:-1], 'covered_combined':covered[-1]}


def qualifies(row):
    case = row['annotation']
    observed = row['candidate']
    run, coverage = observed['run'], observed['coverage']
    rounds = run['retrievals']
    initial = set(coverage['covered_after_each_round'][0])
    final = set(coverage['covered_combined'])
    targets = case['required_evidence']
    group = case['candidate_group']
    if group == 'rewrite':
        return (len(rounds) == 2 and rounds[0]['limits'] == rounds[1]['limits']
                and not rounds[1]['source_titles'] and len(initial) < len(targets) == len(final))
    if group == 'partial':
        initial_sources = {targets[i]['content_key'] for i in initial}
        final_sources = {targets[i]['content_key'] for i in final}
        return len(rounds) == 2 and bool(initial_sources) and initial_sources < final_sources and len(final) == len(targets)
    if group == 'sufficient':
        return (len(rounds) == 1 and len(initial) == len(targets)
                and all(call['purpose'] != 'retrieval_control' for call in run['model_calls']))
    if 'absent_source' in case:
        return case.get('matching_year_documents') == 0 and run['status'] == 'refused' and not observed['result']['references']
    return (case.get('matching_year_documents') == 0 and not rounds[0]['evidence_ids']
            and len(rounds) == 2 and not rounds[1]['evidence_ids'] and run['status'] == 'refused')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--input', type=Path, default=ROOT/'data/eval/campus_public/questions.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['faiss','agent'], required=True)
    parser.add_argument('--case-numbers', type=int, nargs='+', help='CSV 的题目序号，从 1 开始')
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      LANGSMITH_TRACING='false', LANGCHAIN_TRACING_V2='false')
    import torch
    import numpy as np
    from batch_answer import _read_questions

    cases = (None if args.input.suffix == '.csv' else json.loads(args.input.read_text(encoding='utf-8'))['cases'])
    questions = _read_questions(args.input) if cases is None else [case['question'] for case in cases]
    numbers = args.case_numbers or list(range(1,len(questions)+1))
    if not questions or any(number < 1 or number > len(questions) for number in numbers):
        parser.error('序号超出题集范围')
    base = replace(load_settings(args.config), dense_backend='numpy',
                   agentic_retrieval=False, agent_model_control=False)
    changed = replace(base, dense_backend='faiss') if args.backend == 'faiss' else replace(base, agentic_retrieval=True)
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    sync()
    start = perf_counter()
    index = HybridIndex.load(base.index_dir, base.embedding_model, base.reranker_model, base.database_path)
    sync()
    retrieval_load_seconds = perf_counter()-start
    start = perf_counter()
    generator = TransformersGenerator(base.generator_model, base.max_context_tokens,
                                      planner_adapter_path=base.planner_adapter_path)
    sync()
    model_load_seconds = perf_counter()-start
    faiss = None
    if args.backend == 'faiss':
        faiss = load_faiss(base.index_dir, np.load(base.index_dir/'vectors.npy', mmap_mode='r'))
    manifest = {'resources':run_manifest(changed,args.input), 'baseline':json_data(asdict(base)),
                'device':torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                'retrieval_load_seconds':retrieval_load_seconds,'model_load_seconds':model_load_seconds,
                'case_numbers':numbers, 'model_outputs':'real', 'bad_case_tags':BAD_CASES}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.manifest.json').write_text(
        json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    args.output.write_text('',encoding='utf-8')
    with closing(sqlite3.connect(base.database_path.resolve().as_uri()+'?mode=ro', uri=True)) as connection:
        keys = dict(connection.execute('SELECT doc_id, content_key FROM ingestion_state')) if cases else {}
        records = {str(record['id']):record for record in index.records} if cases else {}
        services = {
            'baseline':RAGService(base,index,generator,connection),
            'candidate':RAGService(changed,index,generator,connection)}
        warmup_question = _read_questions(ROOT/'data/eval/campus_public/questions.csv')[4]
        for name, service in services.items():
            index.faiss_index = faiss if name=='candidate' else None
            service.answer(warmup_question)
        for offset, number in enumerate(numbers):
            question = questions[number-1]
            row = {'number':number,'question':question}
            if cases is not None:
                row['annotation'] = cases[number-1]
            order = ('baseline','candidate') if offset % 2 == 0 else ('candidate','baseline')
            for name in order:
                service = services[name]
                index.faiss_index = faiss if name=='candidate' else None
                sync()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = service.answer(question)
                sync()
                row[name] = {'result':asdict(result), 'run':service.run_summary(), 'seconds':perf_counter()-start,
                             'peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
                if cases is not None:
                    case = cases[number-1]
                    row[name]['coverage'] = measure_coverage(case, row[name]['run'], records, keys)
                    row[name]['cited_anchors'] = [
                        i for i,target in enumerate(case.get('required_evidence',[]))
                        if any(keys.get(item.doc_id)==target['content_key'] and
                               anchor(target['excerpt']) in anchor(item.text) for item in result.evidence)]
            if cases is not None:
                row['meets_retrieval_entry_condition'] = qualifies(row)
            append_run(args.output, row)
            print(f'{offset+1}/{len(numbers)}', flush=True)


if __name__ == '__main__':
    main()
