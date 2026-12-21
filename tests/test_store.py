"""store 模块测试：本地/服务模式、ping、重建、写入、召回、统计全分支。"""
import numpy as np
import pytest

from mmrag import config
from qdrant_client.models import PointStruct


def _vec(x=1.0):
    v = np.zeros(config.VECTOR_SIZE, dtype=np.float32)
    v[0] = x
    return v


class TestInitModes:
    def test_local_mode(self, monkeypatch):
        monkeypatch.setattr(config, "LOCAL_MODE", True)
        monkeypatch.setattr(config, "LOCAL_PATH", ":memory:")
        from mmrag.store import Store
        s = Store()
        assert "本地嵌入模式" in s.mode_desc

    def test_service_mode(self, monkeypatch):
        monkeypatch.setattr(config, "LOCAL_MODE", False)
        from mmrag.store import Store
        s = Store(url="http://example:6333")
        assert s.mode_desc == "http://example:6333"


class TestPing:
    def test_local_always_true(self, monkeypatch):
        monkeypatch.setattr(config, "LOCAL_MODE", True)
        monkeypatch.setattr(config, "LOCAL_PATH", ":memory:")
        from mmrag.store import Store
        assert Store().ping() is True

    def test_service_success(self, monkeypatch):
        monkeypatch.setattr(config, "LOCAL_MODE", False)
        from mmrag.store import Store
        calls = {"n": 0}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def get_collections(self):
                calls["n"] += 1

        monkeypatch.setattr("mmrag.store.QdrantClient", FakeClient)
        assert Store().ping() is True
        assert calls["n"] == 1

    def test_service_failure(self, monkeypatch):
        monkeypatch.setattr(config, "LOCAL_MODE", False)

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def get_collections(self):
                raise RuntimeError("连接失败")

        monkeypatch.setattr("mmrag.store.QdrantClient", FakeClient)
        from mmrag.store import Store
        assert Store().ping() is False


class TestCollection:
    def test_recreate_new_collection(self, memory_store):
        assert memory_store.client.collection_exists(memory_store.collection)

    def test_recreate_existing_collection(self, memory_store):
        memory_store.recreate()  # 已存在 -> 走删除分支
        assert memory_store.client.collection_exists(memory_store.collection)

    def test_ensure_collection_when_missing(self, memory_store):
        memory_store.client.delete_collection(memory_store.collection)
        assert not memory_store.client.collection_exists(memory_store.collection)
        memory_store.ensure_collection()
        assert memory_store.client.collection_exists(memory_store.collection)

    def test_ensure_collection_when_exists_noop(self, memory_store):
        before = memory_store.count()
        memory_store.ensure_collection()
        assert memory_store.count() == before


class TestUpsert:
    def test_empty_vectors(self, memory_store):
        assert memory_store.upsert(np.zeros((0, config.VECTOR_SIZE)), []) == 0

    def test_writes_points(self, memory_store):
        n = memory_store.upsert(
            np.array([_vec(1.0), _vec(0.5)]),
            [{"modality": "text"}, {"modality": "image"}],
        )
        assert n == 2
        assert memory_store.count() == 2


class TestSearch:
    def test_search_all_and_with_modality(self, memory_store):
        memory_store.upsert(
            np.array([_vec(1.0), _vec(0.9), _vec(0.1)]),
            [{"modality": "text"}, {"modality": "text"}, {"modality": "image"}],
        )
        all_hits = memory_store.search(_vec(1.0), top_k=3)
        assert len(all_hits) == 3
        text_hits = memory_store.search(_vec(1.0), top_k=3, modality="text")
        assert len(text_hits) == 2
        assert all(h.payload["modality"] == "text" for h in text_hits)

    def test_default_top_k(self, memory_store, monkeypatch):
        monkeypatch.setattr(config, "TOP_K", 2)
        memory_store.upsert(
            np.array([_vec(1.0), _vec(0.9), _vec(0.8)]),
            [{"modality": "text"}] * 3,
        )
        assert len(memory_store.search(_vec(1.0))) == 2


class _Hit:
    def __init__(self, vector, payload):
        self.vector = vector
        self.payload = payload


class TestHybridSearch:
    def test_literal_candidates_normalize_subscript(self, memory_store):
        from mmrag.store import _literal_tokens, _compact
        tokens = _literal_tokens("高度 h₀ =14 mm")
        assert tokens == ["高度", "h0", "14", "mm"]
        assert "高度h014mm" in _compact("压缩试样 高度h0 = 14 mm。")

    def test_literal_requires_min_tokens(self, memory_store, monkeypatch):
        monkeypatch.setattr(config, "LITERAL_MIN_TOKENS", 2)
        from mmrag.store import Store
        assert Store._literal_candidates(memory_store, _vec(), "长度", "text") == []
        assert Store._literal_candidates(memory_store, _vec(), "h0 14 mm", "text") == []

    def test_hybrid_fuses_literal_hit_to_top(self, memory_store):
        # 目标块向量相似度最低，但字面完全匹配，应被 RRF 提到第一。
        target = "原始外径d0 = 14 mm，压缩试样高度h0 = 14 mm。"
        payloads = [
            {"modality": "text", "text": "完全无关的材料参数讨论"},
            {"modality": "text", "text": target},
        ]
        memory_store.upsert(np.array([_vec(1.0), _vec(0.1)]), payloads)
        hits = memory_store.search_hybrid(
            _vec(1.0), "高度 h₀ =14 mm", top_k=2, modality="text",
        )
        assert target in [h.payload["text"] for h in hits]
        assert hits[0].payload["text"] == target
        assert any("literal" in getattr(h, "sources", []) for h in hits)

    def test_hybrid_no_literal_falls_back(self, memory_store):
        memory_store.upsert(np.array([_vec(1.0)]), [{"modality": "text", "text": "无关内容"}])
        hits = memory_store.search_hybrid(_vec(1.0), "没有可匹配的东西", top_k=1)
        assert len(hits) == 1
        assert not hasattr(hits[0], "sources")


class TestCount:
    def test_count_success(self, memory_store):
        memory_store.upsert(np.array([_vec(1.0)]), [{"modality": "text"}])
        assert memory_store.count() == 1

    def test_count_failure_returns_zero(self, memory_store, monkeypatch):
        def broken_count(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(memory_store.client, "count", broken_count)
        assert memory_store.count() == 0
