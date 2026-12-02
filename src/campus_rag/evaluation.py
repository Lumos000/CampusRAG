from __future__ import annotations

from statistics import mean
import re
import unicodedata


BAD_CASES = ('语料缺失', '检索失败', '路由错误', '上下文不全', '规划错误',
             '执行约束', '引用错误', '历史污染', '运行异常')


def normalize_excerpt(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text))


def retrieval_metrics(ranked, relevant):
    """Recall uses annotated positives, and rank counts each evidence unit once."""
    ranked = list(dict.fromkeys(ranked))
    relevant = set(relevant)
    if not relevant:
        return None
    metrics = {}
    for k in (5, 10, 20):
        hits = len(relevant.intersection(ranked[:k]))
        metrics[f'Hit@{k}'] = float(hits > 0)
        metrics[f'Recall@{k}'] = hits / len(relevant)
    metrics['MRR@20'] = next((1 / rank for rank, item in enumerate(ranked[:20], 1)
                               if item in relevant), 0.0)
    return metrics


def average_metrics(rows):
    annotated = [row for row in rows if row is not None]
    return {'annotated_cases':len(annotated), **(
        {key:mean(row[key] for row in annotated) for key in annotated[0]} if annotated else {})}


def retrieval_parameters(settings):
    return dict(bm25_top_k=settings.bm25_top_k, dense_top_k=settings.dense_top_k,
                fusion_top_k=settings.fusion_top_k, final_top_k=20)
