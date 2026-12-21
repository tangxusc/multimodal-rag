"""统一编码器：文本和图片都编码到同一个向量空间。

用中文 CLIP（OFA-Sys/chinese-clip-vit-base-patch16），它的文本塔和图像塔
输出对齐到同一 512 维空间，所以「文案找图」「图找视频帧」才成立。
"""
import functools
import threading

import numpy as np
import torch
from PIL import Image
from transformers import ChineseCLIPModel, ChineseCLIPProcessor

from . import config

_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load():
    """模型只加载一次，进程内复用。

    优先用 MMRAG_MODEL_PATH 指定的本地目录（配合国内 ModelScope 下载），
    否则回退到 HuggingFace 名，由 transformers 自行下载/读缓存。
    """
    source = config.MODEL_PATH or config.MODEL_NAME
    local_only = bool(config.MODEL_PATH)
    print(f"[模型] 加载 {source} ...", flush=True)
    processor = ChineseCLIPProcessor.from_pretrained(
        source, local_files_only=local_only,
    )
    model = ChineseCLIPModel.from_pretrained(
        source, local_files_only=local_only,
    )
    model.eval()
    return model, processor


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2 归一化，配合 Qdrant 余弦相似度。"""
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norm, 1e-12, None)


def _feature_tensor(output) -> torch.Tensor:
    """兼容 transformers 版本差异取出 512 维特征。

    4.x 的 get_*_features 直接返回 Tensor；5.x 返回 ModelOutput，
    句子/图像向量在 pooler_output 里。
    """
    if isinstance(output, torch.Tensor):
        return output
    for key in ("pooler_output", "text_embeds", "image_embeds"):
        value = getattr(output, key, None)
        if isinstance(value, torch.Tensor):
            return value
    # 兜底：对最后一层的 token 维做平均池化
    hidden = getattr(output, "last_hidden_state", None)
    if isinstance(hidden, torch.Tensor):
        return hidden.mean(dim=1)
    raise TypeError(f"无法解析特征输出类型：{type(output)}")


@torch.no_grad()
def embed_texts(texts):
    """文本 -> 向量，返回 (n, 512) 归一化矩阵。"""
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    if not texts:
        return np.zeros((0, config.VECTOR_SIZE), dtype=np.float32)
    with _lock:
        model, processor = _load()
        inputs = processor(
            text=texts, images=None, return_tensors="pt",
            padding=True, truncation=True, max_length=config.MAX_TEXT_LENGTH,
        )
        features = model.get_text_features(**inputs)
    return _normalize(_feature_tensor(features).numpy()).astype(np.float32)


@torch.no_grad()
def embed_images(images):
    """图片 -> 向量。images 为 PIL.Image 列表，返回 (n, 512) 归一化矩阵。"""
    if isinstance(images, Image.Image):
        images = [images]
    images = [im.convert("RGB") for im in images]
    if not images:
        return np.zeros((0, config.VECTOR_SIZE), dtype=np.float32)
    with _lock:
        model, processor = _load()
        inputs = processor(images=images, text=None, return_tensors="pt")
        features = model.get_image_features(**inputs)
    return _normalize(_feature_tensor(features).numpy()).astype(np.float32)


def embed_text(text: str) -> np.ndarray:
    """单条文本向量，返回 (512,)。"""
    return embed_texts([text])[0]


def embed_image(image: Image.Image) -> np.ndarray:
    """单张图片向量，返回 (512,)。"""
    return embed_images([image])[0]
