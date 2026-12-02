"""Measure exact dense search separately from complete real-model retrieval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import _bootstrap  # noqa: F401
import numpy as np

from campus_rag.config import ROOT, load_settings
from campus_rag.evaluation import retrieval_parameters
from campus_rag.index.hybrid import HybridIndex, _faiss, _normalize, load_faiss
from campus_rag.runs import run_manifest


def timings(values):
    return {'median_ms':median(values)*1000, 'p95_ms':float(np.percentile(values, 95))*1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--cases', type=Path, default=ROOT/'data/eval/college_dataset_v3/cases.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error('线程和重复次数必须为正数')
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits
    from dataclasses import replace
    import os
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    settings = load_settings(args.config)
    cases = json.loads(args.cases.read_text(encoding='utf-8'))['cases']
    faiss = _faiss()
    faiss.omp_set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    synchronize = torch.cuda.synchronize if args.device == 'cuda' else lambda: None
    synchronize()
    start = perf_counter()
    index = HybridIndex.load(settings.index_dir, settings.embedding_model, settings.reranker_model,
                             settings.database_path, device=args.device)
    synchronize()
    numpy_load = perf_counter() - start
    vectors = np.load(settings.index_dir / 'vectors.npy', mmap_mode='r')
    start = perf_counter()
    faiss_index = load_faiss(settings.index_dir, vectors)
    faiss_extra_load = perf_counter() - start
    parameters = retrieval_parameters(settings)
    samples = []
    with threadpool_limits(limits=args.threads, user_api='blas'):
        pools = threadpool_info()
        vectors = _normalize(index.embedder.encode_queries([case['question'] for case in cases]))
        for trial in range(args.repeats + 1):
            for case, vector in zip(cases, vectors):
                if trial == 0 and case not in cases[:2]:
                    break
                row = {'case_id':case['id'], 'trial':trial, 'backends':{}}
                rankings = {}
                for backend in (('numpy','faiss') if trial % 2 else ('faiss','numpy')):
                    index.faiss_index = faiss_index if backend == 'faiss' else None
                    start = perf_counter()
                    rank = index.search_vector(vector, settings.dense_top_k)
                    vector_seconds = perf_counter() - start
                    synchronize()
                    start = perf_counter()
                    result = index.search(case['question'], **parameters)
                    synchronize()
                    row['backends'][backend] = {'vector_seconds':vector_seconds, 'search_seconds':perf_counter()-start,
                                                'evidence_ids':[item.evidence_id for item in result]}
                    rankings[backend] = rank
                if trial == 0:
                    continue
                a, b = (dict(rankings[name]) for name in ('numpy','faiss'))
                common = a.keys() & b.keys()
                delta = max((abs(a[key]-b[key]) for key in common), default=0)
                numpy_ids, faiss_ids = [list(rankings[name]) for name in ('numpy','faiss')]
                row['vector_max_abs_score_delta'] = delta
                row['vector_rank_equal'] = list(a) == list(b)
                row['vector_disagreements'] = [
                    {'rank':rank, 'numpy_record':i, 'faiss_record':j, 'score_gap':abs(s-t)}
                    for rank, ((i,s),(j,t)) in enumerate(zip(numpy_ids,faiss_ids), 1) if i != j]
                samples.append(row)
    report = {'manifest':run_manifest(replace(settings, dense_backend='faiss'), args.cases),
              'device':args.device, 'pools':pools, 'torch_threads':torch.get_num_threads(),
              'faiss_threads':faiss.omp_get_max_threads(), 'parameters':parameters,
              'base_loading_seconds':numpy_load, 'faiss_extra_loading_seconds':faiss_extra_load,
              'numpy_vectors_bytes':index.vectors.nbytes,
              'faiss_extra_flat_vector_bytes':int(faiss_index.ntotal*faiss_index.code_size),
              'timings':{backend:{kind:timings([row['backends'][backend][kind] for row in samples])
                                  for kind in ('vector_seconds','search_seconds')}
                         for backend in ('numpy','faiss')},
              'samples':samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['timings'],indent=2))


if __name__ == '__main__':
    main()
