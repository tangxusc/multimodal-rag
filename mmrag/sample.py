"""生成演示用的样例素材：带公式和图表的 PDF + 图片 + 视频。

目的不是数据多真实，而是覆盖「PDF 公式/图片、独立图片、视频」三类输入，
让三种召回方式都有东西可查。
"""
import math
from pathlib import Path

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config


def _font(size):
    for candidate in [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_images(outdir: Path):
    """造 3 张特征明显的图：红色圆形、蓝色方形、绿色三角形。"""
    specs = [
        ("red_circle.png", (220, 60, 420, 260), "ellipse", (230, 70, 190, 230), "红色圆形"),
        ("blue_square.png", (220, 60, 420, 260), "rect", (230, 70, 190, 230), "蓝色正方形"),
        ("green_triangle.png", (260, 230, 380, 70), "polygon", None, "绿色三角形"),
    ]
    made = []
    for name, box, shape, _, label in specs:
        im = Image.new("RGB", (480, 320), "white")
        d = ImageDraw.Draw(im)
        if shape == "ellipse":
            d.ellipse(box, fill=(220, 40, 40))
        elif shape == "rect":
            d.rectangle(box, fill=(40, 90, 220))
        else:
            d.polygon(box, fill=(40, 180, 90))
        d.text((20, 285), label, font=_font(22), fill=(0, 0, 0))
        p = outdir / name
        im.save(p)
        made.append(p)
    return made


def make_pdf(outdir: Path) -> Path:
    """造一份含标题、正文、数学公式、折线图、表格的 PDF。"""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4

    # 标题 + 正文
    page.insert_text((60, 80), "Multimodal RAG Report 2026", fontsize=22, fontname="helv")
    body = [
        "This report shows how text, formulas, figures and videos",
        "are embedded into one shared vector space for retrieval.",
        "A query can be text, an image, or a frame from a video.",
        "Cross-modal search means a text query can find figures.",
    ]
    y = 120
    for line in body:
        page.insert_text((60, y), line, fontsize=12, fontname="helv")
        y += 20

    # 数学公式：直接用 CLIP 图像塔去认公式的视觉形态
    page.insert_text((60, 250), "Key formula (Gaussian / attention):", fontsize=13, fontname="helv")
    page.insert_text((70, 285), "E = m c^2      a^2 + b^2 = c^2", fontsize=16, fontname="helv")
    page.insert_text((70, 312), "softmax(Q K^T / sqrt(d)) V", fontsize=15, fontname="helv")

    # 折线图：画成图片贴进 PDF，走图像塔
    chart = Image.new("RGB", (470, 220), "white")
    d = ImageDraw.Draw(chart)
    d.line((40, 180, 450, 180), fill=(0, 0, 0), width=2)
    d.line((40, 20, 40, 180), fill=(0, 0, 0), width=2)
    pts = [(60 + i * 55, 170 - int(60 * math.sin(i / 2.0) ** 2)) for i in range(8)]
    d.line(pts, fill=(30, 100, 220), width=4)
    for p in pts:
        d.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=(220, 40, 40))
    d.text((12, 8), "Recall accuracy", font=_font(15), fill=(0, 0, 0))
    chart_bytes = io_bytes(chart)
    page.insert_image(fitz.Rect(60, 350, 530, 570), stream=chart_bytes)

    # 表格文字
    page.insert_text((60, 610), "Table 1: Modality -> encoder", fontsize=13, fontname="helv")
    for i, line in enumerate([
        "PDF text      -> text tower",
        "PDF formula   -> image tower (page render)",
        "Image         -> image tower",
        "Video frame   -> image tower",
    ]):
        page.insert_text((70, 640 + i * 22), line, fontsize=12, fontname="helv")

    out = outdir / "multimodal_report.pdf"
    doc.save(out)
    doc.close()
    return out


def io_bytes(im: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_video(outdir: Path) -> Path:
    """造一段 6 秒视频：前 3 秒红色圆，后 3 秒蓝色方，测试视频帧召回。"""
    out = outdir / "shapes_motion.mp4"
    fps, seconds = 10, 6
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (480, 320))
    for i in range(fps * seconds):
        frame = np.full((320, 480, 3), 255, dtype=np.uint8)
        if i < fps * seconds / 2:
            cv2.circle(frame, (120 + i * 2, 160), 45, (40, 40, 220), -1)
        else:
            cv2.rectangle(frame, (260, 100), (360, 220), (220, 90, 40), -1)
        writer.write(frame)
    writer.release()
    return out


def build_samples() -> dict:
    """生成全部样例，返回各类路径。"""
    outdir = config.SAMPLE_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    print("[样例] 生成演示素材 ...")
    return {
        "pdf": make_pdf(outdir),
        "images": make_images(outdir),
        "video": make_video(outdir),
    }
