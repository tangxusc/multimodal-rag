"""把 PDF / 图片 / 视频拆成可向量化的内容单元，并写入 Qdrant。

PDF：文本切成块（走文本塔）+ 内嵌图片 + 整页渲染图（公式、表格、图表走图像塔）
图片：整张图（走图像塔）
视频：按间隔抽帧（走图像塔），帧上带时间戳
"""
import io
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from tqdm import tqdm

from . import config, embed
from .store import Store

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
PDF_EXTS = {".pdf"}


# 句末标点优先，其次分句标点；在这些位置断开不会丢数值和单位。
_SENTENCE_END = set("。！？；!?;")
_CLAUSE_END = set("，,、：:")


def _split_units(text: str, punctuations: set) -> list:
    """按标点把文本切成带标点的单元，末尾不足一个单元的残余也保留。"""
    units, cur = [], ""
    for ch in text:
        cur += ch
        if ch in punctuations:
            units.append(cur)
            cur = ""
    if cur:
        units.append(cur)
    return units


def _chunk_chars(text: str, size: int, overlap: int) -> list:
    """兜底：单元本身超长时按字符滑窗硬切。"""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def _chunk_text(text: str, size: int, overlap: int):
    """按句切文本，每块不超过 size 字符。

    CLIP 文本塔只有 52 token，中文按字切 token，块太长会被静默截断，
    块尾的数值/单位进不了向量。这里优先在句末、分句标点断开，
    只有单个分句仍超长才按字符硬切。相邻块带少量重叠保留上下文。
    """
    text = " ".join(text.split())
    if not text:
        return []

    # 第一层：切句；第二层：超长句再按逗号切；第三层：超长分句按字符切。
    # 标记 hard=True 的片段已经自带重叠，直接成块，不再参与累积。
    pieces = []
    for sentence in _split_units(text, _SENTENCE_END):
        if len(sentence) <= size:
            pieces.append((sentence, False))
            continue
        for clause in _split_units(sentence, _CLAUSE_END):
            if len(clause) <= size:
                pieces.append((clause, False))
            else:
                pieces.extend((c, True) for c in _chunk_chars(clause, size, overlap))

    # 把标点片段攒成块，尽量贴近 size；相邻块重叠一点文本。
    chunks, buf = [], ""
    for piece, hard in pieces:
        if hard:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(piece)
            continue
        if not buf:
            buf = piece
        elif len(buf) + len(piece) <= size:
            buf += piece
        else:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap > 0 else ""
            candidate = tail + piece
            buf = candidate if len(candidate) <= size else piece
    if buf:
        chunks.append(buf)
    return chunks


def ingest_pdf(path: Path, store: Store, render_pages: bool = True) -> dict:
    doc = fitz.open(path)
    text_vecs, text_payloads = [], []
    image_vecs, image_payloads = [], []

    for pno, page in enumerate(tqdm(doc, desc=f"  PDF 页面", leave=False)):
        raw = page.get_text("text")
        for chunk in _chunk_text(raw, config.PDF_CHUNK_CHARS, config.PDF_CHUNK_OVERLAP):
            text_payloads.append({
                "modality": "text", "source": str(path), "name": path.name,
                "page": pno + 1, "text": chunk,
            })

        # 内嵌图片：PDF 里单独存的位图
        for idx, xref in enumerate(page.get_images(full=True)):
            try:
                data = doc.extract_image(xref[0])
                im = Image.open(io.BytesIO(data["image"]))
                image_payloads.append((im, {
                    "modality": "image", "source": str(path), "name": path.name,
                    "page": pno + 1, "origin": "embedded", "index": idx,
                }))
            except Exception:
                continue

        # 整页渲染：公式、表格、流程图通常是矢量绘制，抓位图才召回得到
        if render_pages:
            pix = page.get_pixmap(dpi=config.PDF_RENDER_DPI)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            image_payloads.append((im, {
                "modality": "page", "source": str(path), "name": path.name,
                "page": pno + 1, "origin": "render",
                "text_preview": raw[:200].strip(),
            }))
    doc.close()

    n_text = store.upsert(embed.embed_texts([p["text"] for p in text_payloads]), text_payloads)
    if image_payloads:
        imgs = [x[0] for x in image_payloads]
        # CLIP 默认 224，先缩放避免大图撑爆显存/内存
        imgs = [im.copy().resize((224, 224)) for im in imgs]
        n_img = store.upsert(embed.embed_images(imgs), [x[1] for x in image_payloads])
    else:
        n_img = 0
    n_page = sum(1 for _, p in image_payloads if p.get("modality") == "page")
    n_embedded = sum(1 for _, p in image_payloads if p.get("modality") == "image")
    return {"text": n_text, "image": n_embedded, "page": n_page}


def ingest_image(path: Path, store: Store) -> dict:
    im = Image.open(path)
    vec = embed.embed_image(im.resize((224, 224)))
    n = store.upsert(vec.reshape(1, -1), [{
        "modality": "image", "source": str(path), "name": path.name,
        "width": im.width, "height": im.height,
    }])
    return {"image": n}


def _sample_frames(path: Path, interval: float):
    """按时间隔抽帧，返回 (PIL.Image, 秒数) 列表。"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * interval)))
    frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((Image.fromarray(rgb), round(idx / fps, 2)))
        idx += 1
    cap.release()
    return frames, total / fps


def ingest_video(path: Path, store: Store, interval: float = None) -> dict:
    interval = interval or config.VIDEO_FRAME_INTERVAL
    frames, duration = _sample_frames(path, interval)
    if not frames:
        return {"frame": 0}
    imgs = [im.resize((224, 224)) for im, _ in frames]
    vecs = embed.embed_images(imgs)
    payloads = [{
        "modality": "frame", "source": str(path), "name": path.name,
        "time_sec": t, "duration": round(duration, 2),
    } for _, t in frames]
    n = store.upsert(vecs, payloads)
    return {"frame": n, "duration": round(duration, 2)}


def ingest_path(path: Path, store: Store, **kwargs) -> dict:
    """按扩展名自动分派。"""
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        return ingest_pdf(path, store, **kwargs)
    if ext in IMAGE_EXTS:
        return ingest_image(path, store)
    if ext in VIDEO_EXTS:
        return ingest_video(path, store, **kwargs)
    raise ValueError(f"不支持的文件类型：{ext}（支持 PDF / 图片 / 视频）")
