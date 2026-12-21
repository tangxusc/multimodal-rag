"""测试公共夹具：假模型、假编码器、临时目录、内存 Qdrant。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# 保证从项目根目录导入 mmrag
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mmrag import config  # noqa: E402


@pytest.fixture
def fake_model(monkeypatch):
    """用假模型替换 _load，返回可控的 512 维特征，避免加载 720MB 真模型。"""
    from mmrag import embed

    class FakeProcessor:
        def __call__(self, **kwargs):
            # 无论文本还是图片调用，都返回统一的 _n 供假模型推断 batch
            text = kwargs.get("text")
            images = kwargs.get("images")
            n = len(text) if text is not None else (len(images) if images else 1)
            return {"_n": n}

    class FakeModel:
        def eval(self):
            return self

        def get_text_features(self, **kwargs):
            return torch.ones((kwargs["_n"], 512))

        def get_image_features(self, **kwargs):
            return torch.ones((kwargs["_n"], 512))

    # 先清掉真实的 lru_cache 包装，再替换，避免对 lambda 调 cache_clear
    original = embed._load
    if hasattr(original, "cache_clear"):
        original.cache_clear()
    monkeypatch.setattr(embed, "_load", lambda: (FakeModel(), FakeProcessor()))
    yield


@pytest.fixture
def memory_store(monkeypatch):
    """内存模式的 Store，每个测试独立。"""
    from mmrag.store import Store
    monkeypatch.setattr(config, "LOCAL_MODE", True)
    monkeypatch.setattr(config, "LOCAL_PATH", ":memory:")
    s = Store()
    s.recreate()
    return s


@pytest.fixture
def sample_png(tmp_path):
    from PIL import Image
    p = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), (255, 0, 0)).save(p)
    return p
