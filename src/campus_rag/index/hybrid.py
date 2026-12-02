from __future__ import annotations

import json
import sqlite3
import re
from contextlib import closing
from pathlib import Path

import numpy as np

from campus_rag.index.bm25 import BM25Index
from campus_rag.types import Evidence
from campus_rag.tools.temporal import matches_period, question_periods
from campus_rag.ingest.navigation import navigation_chunk
from campus_rag.runs import file_sha256


def validate_records(records, connection):
    fields = ('text', 'kind', 'doc_id', 'table_id', 'heading_path', 'title',
              'source_url', 'department', 'published_at')
    chunks = {row[0]: tuple(row[1:]) for row in connection.execute(
        'SELECT c.id,c.text,c.kind,c.doc_id,c.table_id,c.heading_path,'
        'd.title,d.source_url,d.department,d.published_at '
        'FROM chunks c JOIN documents d ON d.id=c.doc_id')}
    if (len(chunks) != len(records) or {r['id'] for r in records} != set(chunks)
            or any(tuple(r.get(k) for k in fields) != chunks[r['id']] for r in records)):
        raise ValueError('索引与数据库分块不一致，请使用配套数据库和索引')


class HybridIndex:
    def __init__(self, records: list[dict], vectors: np.ndarray | None = None, embedder=None, reranker=None):
        self.records = records
        self.bm25 = BM25Index([record["text"] for record in records])
        self.vectors = _normalize(vectors) if vectors is not None else None
        self.embedder = embedder
        self.reranker = reranker
        self.faiss_index = None
        self.navigation_tables = {r.get('table_id') for r in records if r.get('table_id') is not None and navigation_chunk(r['text'])}
        self.document_titles = sorted({r.get('title','') for r in records})

    def declared_title(self, query, periods):
        """Bind an unquoted document header only when its year and title resolve uniquely."""
        if '《' in query or len(periods) != 1:
            return None
        head = re.match(r'^(?:请问|按|根据|依据|参照|依照)?\s*([^，,。？?]{6,80}?(?:章程|办法|规定|指南|通知))(?=中|内|[，,：:]|规定)', query)
        if not head or periods[0] not in head[1]:
            return None
        def normalize(title):
            return re.sub(r'20\d{2}年(?:的)?', '', re.sub(r'\s+', '', title)).removeprefix('南京邮电大学')
        match = normalize(head[1])
        titles = [title for title in self.document_titles if matches_period(title, None, periods)
                  and normalize(title) == match]
        return titles[0] if len(titles) == 1 else None

    @classmethod
    def load(cls, index_dir: str | Path, embedding_model: str | Path, reranker_model: str | Path | None = None,
             database_path: str | Path | None = None, *, dense_backend='numpy', device=None,
             use_dense=True):
        directory = Path(index_dir)
        with (directory / 'records.jsonl').open(encoding='utf-8') as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        vectors = np.load(directory / "vectors.npy")
        if vectors.shape != (len(records), 512) or not np.isfinite(vectors).all():
            raise ValueError('索引记录与 BGE 向量不匹配，请重建索引')
        if database_path is not None:
            with closing(sqlite3.connect(Path(database_path).resolve().as_uri() + '?mode=ro', uri=True)) as connection:
                validate_records(records, connection)
        faiss_index = load_faiss(directory, vectors) if dense_backend == 'faiss' else None
        device_options = {} if device is None else {'device': device}
        embedder = LocalEmbedder(embedding_model, **device_options) if use_dense else None
        reranker = LocalReranker(reranker_model, **device_options) if reranker_model and Path(reranker_model).exists() else None
        index = cls(records, vectors, embedder, reranker)
        index.faiss_index = faiss_index
        return index

    def search(
        self, query: str, bm25_top_k: int = 40, dense_top_k: int = 40,
        fusion_top_k: int = 25, final_top_k: int = 8, mode: str = "rerank", time_range=None,
        source_titles=(),
    ) -> list[Evidence]:
        if mode not in {"bm25", "dense", "hybrid", "rerank"}:
            raise ValueError(f"不支持的检索模式：{mode}")
        periods = question_periods(query) if time_range is None else time_range
        eligible = {i for i,r in enumerate(self.records)
                    if r.get('table_id') not in self.navigation_tables
                    and matches_period(r.get('title',''),r.get('published_at'),periods)}
        # A topic word is not a document boundary. Only explicitly quoted,
        # resolvable source names may constrain the search domain.
        titles = [re.sub(r'\s+','',s) for s in re.findall(r'《([^》]+)》',query)]
        declared = self.declared_title(query, periods) if not titles else None
        title_matches = [{i for i in eligible
                          if title in re.sub(r'\s+','',self.records[i].get('title',''))} for title in titles]
        named = set().union(*title_matches) if title_matches and all(title_matches) else None
        allowed = eligible if named is None else eligible & named
        if declared:
            allowed = {i for i in allowed if self.records[i].get('title') == declared}
        if source_titles:
            focus = {re.sub(r'\s+', '', title) for title in source_titles}
            if not focus <= set(titles):
                raise ValueError('补检来源必须来自原问题指定的资料')
            allowed = {i for i in allowed if any(
                title in re.sub(r'\s+', '', self.records[i].get('title', '')) for title in focus)}
        if not allowed:
            return []
        if mode != "dense":
            bm25 = [(i,s) for i,s in self.bm25.search(query, len(self.records)) if i in allowed][:bm25_top_k]
        if mode == "bm25":
            return [self._evidence(index, score) for index, score in bm25[:final_top_k]]
        dense = self._dense_search(query, dense_top_k, allowed)
        if mode == "dense":
            return [self._evidence(index, score) for index, score in dense[:final_top_k]]
        fused = reciprocal_rank_fusion([bm25, dense], k=60)[:fusion_top_k]
        candidates = [(index, self.records[index]["text"]) for index, _ in fused]
        if mode == "rerank" and self.reranker and candidates:
            scores = self.reranker.score(query, [text for _, text in candidates])
            ordered = sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
            ranked = [(candidate[0], float(score)) for candidate, score in ordered[:final_top_k]]
        else:  # hybrid mode, or reranker intentionally unavailable
            score_map = dict(fused)
            ranked = [(index, score_map[index]) for index, _ in candidates[:final_top_k]]
        return [self._evidence(index, score) for index, score in ranked]

    def _dense_search(self, query: str, top_k: int, allowed=None) -> list[tuple[int, float]]:
        if self.embedder is None or self.vectors is None or not len(self.vectors) or top_k <= 0 or allowed == set():
            return []
        vector = _normalize(self.embedder.encode_queries([query]))[0]
        return self.search_vector(vector, top_k, allowed)

    def search_vector(self, vector, top_k, allowed=None):
        if top_k <= 0 or not len(self.vectors) or allowed == set():
            return []
        faiss_index = self.faiss_index
        if faiss_index is not None:
            params = None
            if allowed is not None and len(allowed) < len(self.vectors):
                faiss = _faiss()
                indices = np.asarray(sorted(allowed), dtype=np.int64)
                selector = faiss.IDSelectorBatch(indices)
                params = faiss.SearchParameters(sel=selector)
            count = len(self.vectors) if allowed is None else len(allowed)
            scores, ids = faiss_index.search(np.ascontiguousarray(vector[None], dtype=np.float32),
                                            min(top_k, count), params=params)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        scores = self.vectors @ vector
        if allowed is not None:
            mask = np.zeros(len(scores), dtype=bool)
            mask[list(allowed)] = True
            scores[~mask] = -np.inf
        indexes = np.argsort(-scores)[:top_k]
        return [(int(index), float(scores[index])) for index in indexes if np.isfinite(scores[index])]

    def _evidence(self, index: int, score: float) -> Evidence:
        record = self.records[index]
        return Evidence(
            evidence_id=str(record["id"]), text=record["text"], score=score,
            doc_id=int(record["doc_id"]), title=record["title"],
            source_url=record["source_url"], department=record.get("department", ""),
            published_at=record.get("published_at"), chunk_id=str(record["id"]),
            table_id=record.get("table_id"),
        )


def reciprocal_rank_fusion(result_lists: list[list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for results in result_lists:
        for rank, (index, _) in enumerate(results, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class LocalEmbedder:
    def __init__(self, model_path: str | Path, device=None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_path), local_files_only=True, device=device)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True))

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        instructed = [f"为这个句子生成表示以用于检索相关文章：{query}" for query in queries]
        return np.asarray(self.model.encode(instructed, normalize_embeddings=True, show_progress_bar=False))


class LocalReranker:
    def __init__(self, model_path: str | Path, device=None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(str(model_path), local_files_only=True, max_length=512, device=device)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, passage) for passage in passages], batch_size=4,
                                            show_progress_bar=False))


def build_index(records: list[dict], index_dir: str | Path, embedding_model: str | Path, *, dense_backend='numpy') -> None:
    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    embedder = LocalEmbedder(embedding_model)
    vectors = embedder.encode_documents([record["text"] for record in records])
    np.save(directory / "vectors.npy", vectors)
    if dense_backend == 'faiss':
        build_faiss(directory)


def _faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError('FAISS 后端需要安装 faiss-cpu') from exc
    return faiss


def _index_manifest(directory, vectors):
    files = {}
    for name in ('records.jsonl', 'vectors.npy', 'dense.faiss'):
        files[name] = file_sha256(directory / name)
    return {'count': len(vectors), 'dimension': vectors.shape[1], 'sha256': files}


def build_faiss(directory):
    faiss = _faiss()
    directory = Path(directory)
    vectors = np.load(directory / 'vectors.npy', allow_pickle=False)
    with (directory / 'records.jsonl').open(encoding='utf-8') as stream:
        count = sum(bool(line.strip()) for line in stream)
    if vectors.shape != (count, 512) or not count or not np.isfinite(vectors).all():
        raise ValueError('FAISS 构建要求配套的 BGE 向量与记录')
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(_normalize(vectors)))
    faiss.write_index(index, str(directory / 'dense.faiss'))
    (directory / 'dense.faiss.json').write_text(
        json.dumps(_index_manifest(directory, vectors), indent=2), encoding='utf-8')


def load_faiss(directory, vectors):
    faiss = _faiss()
    try:
        manifest = json.loads((directory / 'dense.faiss.json').read_text(encoding='utf-8'))
        if manifest != _index_manifest(directory, vectors):
            raise ValueError('清单哈希不匹配')
        index = faiss.read_index(str(directory / 'dense.faiss'))
        if not isinstance(index, faiss.IndexFlatIP) or (index.ntotal, index.d) != vectors.shape:
            raise ValueError('索引类型或形状不匹配')
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError('FAISS 索引缺失或与记录和向量不匹配，请重建 FAISS 派生索引') from exc
    return index


def _normalize(vectors: np.ndarray | None) -> np.ndarray | None:
    if vectors is None:
        return None
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return array / norms
