"""Qdrant 向量库封装：建集合、写入、相似度召回、统计。"""
import re
import unicodedata
import uuid
from types import SimpleNamespace

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams,
)

from . import config


# 下标/全角字符统一成 ASCII：h₀ -> h0，＝ -> =，( -> ( 等。
_ALNUM = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _literal_tokens(text: str) -> list:
    """从查询里提取字母数字 token，单字符丢掉以降噪。"""
    norm = _ALNUM.sub(" ", _normalize(text))
    return [t for t in norm.split() if len(t) >= 2]


def _compact(text: str) -> str:
    """紧凑形式用于子串匹配，让「压缩试样高度」仍能命中「压缩试样 高度h0」。"""
    return _ALNUM.sub("", _normalize(text))


class Store:
    def __init__(self, url: str = None, collection: str = None):
        self.url = url or config.QDRANT_URL
        self.collection = collection or config.COLLECTION
        if config.LOCAL_MODE:
            # 本地嵌入模式：无需 Docker，数据存在磁盘上
            self.client = QdrantClient(path=config.LOCAL_PATH)
            self.mode_desc = f"本地嵌入模式 {config.LOCAL_PATH}"
        else:
            self.client = QdrantClient(url=self.url, timeout=30)
            self.mode_desc = self.url

    def ping(self) -> bool:
        if config.LOCAL_MODE:
            return True
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def recreate(self):
        """重建集合（会清掉旧数据）。"""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=config.VECTOR_SIZE, distance=Distance.COSINE,
            ),
        )
        print(f"[Qdrant] 已重建集合 {self.collection}")

    def ensure_collection(self):
        if not self.client.collection_exists(self.collection):
            self.recreate()

    def upsert(self, vectors, payloads):
        """批量写入。vectors 为 (n, 512) 矩阵，payloads 为等长字典列表。"""
        if len(vectors) == 0:
            return 0
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec.tolist(),
                payload=payload,
            )
            for vec, payload in zip(vectors, payloads)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def search(self, vector, top_k: int = None, modality: str = None):
        """向量召回。modality 可选：text / image / page / frame。"""
        top_k = top_k or config.TOP_K
        query_filter = None
        if modality:
            query_filter = Filter(
                must=[FieldCondition(key="modality", match=MatchValue(value=modality))]
            )
        hits = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points
        return hits

    def _literal_candidates(self, vector, query_text: str, modality: str = None):
        """字面召回：扫描 payload 文本，返回按命中 token 数排序的 (id, cosine, payload)。

        CLIP 对精确数值和下标符号不敏感，向量通道排不准时才靠这里把
        「h0 = 14 mm」这类字面量捞回来。库规模大时应换倒排索引。
        """
        tokens = _literal_tokens(query_text)
        if len(tokens) < config.LITERAL_MIN_TOKENS:
            return []

        query_filter = None
        if modality:
            query_filter = Filter(
                must=[FieldCondition(key="modality", match=MatchValue(value=modality))]
            )
        records, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=query_filter,
            limit=10000,
            with_payload=True,
            with_vectors=True,
        )
        query_vec = np.asarray(vector, dtype=np.float32)
        scored = []
        for rec in records:
            payload = rec.payload or {}
            text = payload.get("text") or payload.get("text_preview") or ""
            compact = _compact(text)
            matched = sum(1 for t in tokens if t in compact)
            if matched < config.LITERAL_MIN_TOKENS:
                continue
            cosine = float(np.dot(query_vec, np.asarray(rec.vector, dtype=np.float32)))
            scored.append((rec.id, cosine, payload, matched))

        scored.sort(key=lambda x: (-x[3], -x[1]))
        return scored

    def search_hybrid(self, vector, query_text: str, top_k: int = None, modality: str = None):
        """向量 + 字面双通道召回，按字面覆盖率融合排序。

        RRF 对「两路都弱」的结果加分过多，精确数值查询会被 d0=14mm 这类
        部分命中的块挤掉。这里命中字面时改用覆盖率主导、余弦辅助；
        没有有效字面命中则退化为纯向量排序。

        返回对象带 score（余弦相似度，供展示）和 payload；
        另带 fusion_score 与 sources 记录融合依据。
        """
        top_k = top_k or config.TOP_K
        pool = max(top_k * 4, 20)
        vector_hits = self.search(vector, top_k=pool, modality=modality)
        literal = self._literal_candidates(vector, query_text, modality=modality)
        if not literal:
            return vector_hits[:top_k]

        token_total = len(_literal_tokens(query_text))
        fused = {}
        for hit in vector_hits:
            fused[hit.id] = {
                "score": float(hit.score), "payload": hit.payload,
                "coverage": 0.0, "sources": ["vector"],
            }
        for pid, cosine, payload, matched in literal:
            coverage = matched / token_total
            entry = fused.get(pid)
            if entry is None:
                entry = {"score": cosine, "payload": payload, "coverage": 0.0, "sources": []}
                fused[pid] = entry
            if "literal" not in entry["sources"]:
                entry["sources"].append("literal")
                entry["coverage"] = coverage
                # 命中字面时余弦分按新算的值刷新，避免向量池遗漏导致分数缺失
                entry["score"] = cosine

        for entry in fused.values():
            cov = entry["coverage"]
            if cov > 0:
                entry["fusion_score"] = (
                    config.LITERAL_WEIGHT * cov
                    + config.VECTOR_WEIGHT * entry["score"]
                )
            else:
                entry["fusion_score"] = entry["score"]

        ordered = sorted(
            fused.values(), key=lambda e: (-e["fusion_score"], -e["score"])
        )[:top_k]
        return [
            SimpleNamespace(
                id=None, score=e["score"], payload=e["payload"],
                fusion_score=e["fusion_score"], sources=e["sources"],
            )
            for e in ordered
        ]

    def count(self) -> int:
        try:
            return self.client.count(
                collection_name=self.collection, exact=True,
            ).count
        except Exception:
            return 0
