"""ingest 模块测试：文本切块、PDF/图片/视频导入、分派与异常分支。"""
from pathlib import Path

import numpy as np
import pytest

from mmrag import config, ingest


class FakeStore:
    def __init__(self):
        self.calls = []

    def upsert(self, vectors, payloads):
        self.calls.append((vectors, payloads))
        return len(payloads)


@pytest.fixture
def stub_embed(monkeypatch):
    """让编码器返回固定 512 维向量，不加载真模型。"""
    def fake_texts(texts):
        return np.ones((len(texts), config.VECTOR_SIZE), dtype=np.float32)

    def fake_images(images):
        return np.ones((len(images), config.VECTOR_SIZE), dtype=np.float32)

    def fake_image(image):
        return np.ones(config.VECTOR_SIZE, dtype=np.float32)

    monkeypatch.setattr(ingest.embed, "embed_texts", fake_texts)
    monkeypatch.setattr(ingest.embed, "embed_images", fake_images)
    monkeypatch.setattr(ingest.embed, "embed_image", fake_image)


class TestChunkText:
    def test_empty(self):
        assert ingest._chunk_text("   ", 10, 2) == []

    def test_short_text_single_chunk(self):
        assert ingest._chunk_text("hello world", 50, 5) == ["hello world"]

    def test_long_text_splits_with_overlap(self):
        # 无标点的长串：按字符硬切，相邻块保留重叠
        text = "".join(str(i % 10) for i in range(25))
        chunks = ingest._chunk_text(text, 10, 3)
        assert len(chunks) > 1
        assert all(len(c) <= 10 for c in chunks)
        assert chunks[0][-3:] == chunks[1][:3]

    def test_sentence_boundary_keeps_measurements(self):
        # 数值+单位不能被切散：句子边界优先，短分句整体保留
        text = "管材原始外径d0 = 14 mm，壁厚t0 = 1 mm，压缩试样高度h0 = 14 mm。对于压缩试样，高径比h0 /d0 = 1，"
        chunks = ingest._chunk_text(text, 45, 8)
        assert any("高度h0 = 14 mm" in c for c in chunks)
        assert all(len(c) <= 45 for c in chunks)

    def test_last_chunk_boundary(self):
        text = "abcdefghij"
        assert ingest._chunk_text(text, 10, 2) == ["abcdefghij"]


class TestIngestImage:
    def test_ingests_with_metadata(self, stub_embed, sample_png):
        store = FakeStore()
        result = ingest.ingest_image(sample_png, store)
        assert result == {"image": 1}
        payload = store.calls[0][1][0]
        assert payload["modality"] == "image"
        assert payload["name"] == "sample.png"
        assert payload["width"] == payload["height"] == 32


class TestIngestVideo:
    def test_samples_frames_with_timestamps(self, stub_embed, monkeypatch, tmp_path):
        from PIL import Image
        monkeypatch.setattr(
            ingest, "_sample_frames",
            lambda path, interval: ([(Image.new("RGB", (32, 32)), 0.0),
                                     (Image.new("RGB", (32, 32)), 2.0)], 6.0),
        )
        store = FakeStore()
        result = ingest.ingest_video(tmp_path / "v.mp4", store, interval=1.0)
        assert result["frame"] == 2
        assert result["duration"] == 6.0
        payloads = store.calls[0][1]
        assert all(p["modality"] == "frame" for p in payloads)

    def test_no_frames_returns_zero(self, stub_embed, monkeypatch, tmp_path):
        monkeypatch.setattr(ingest, "_sample_frames", lambda path, interval: ([], 0.0))
        store = FakeStore()
        assert ingest.ingest_video(tmp_path / "v.mp4", store) == {"frame": 0}

    def test_default_interval(self, stub_embed, monkeypatch, tmp_path):
        captured = {}
        from PIL import Image
        def fake(path, interval):
            captured["interval"] = interval
            return ([(Image.new("RGB", (8, 8)), 0.0)], 1.0)
        monkeypatch.setattr(ingest, "_sample_frames", fake)
        ingest.ingest_video(tmp_path / "v.mp4", FakeStore())
        assert captured["interval"] == config.VIDEO_FRAME_INTERVAL


class TestIngestPdf:
    def test_ingests_text_images_page(self, stub_embed, tmp_path):
        import fitz
        from PIL import Image
        pdf = tmp_path / "doc.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "hello pdf world")
        im = Image.new("RGB", (20, 20), "blue")
        import io
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        page.insert_image(fitz.Rect(50, 80, 100, 130), stream=buf.getvalue())
        doc.save(pdf)
        doc.close()

        store = FakeStore()
        result = ingest.ingest_pdf(pdf, store)
        assert result["text"] >= 1
        assert result["image"] >= 1  # 内嵌图
        assert result["page"] == 1   # 整页渲染

    def test_no_render_pages(self, stub_embed, tmp_path):
        import fitz
        pdf = tmp_path / "plain.pdf"
        doc = fitz.open()
        doc.new_page().insert_text((50, 50), "text only")
        doc.save(pdf)
        doc.close()
        result = ingest.ingest_pdf(pdf, FakeStore(), render_pages=False)
        assert result["page"] == 0

    def test_bad_embedded_image_is_skipped(self, stub_embed, tmp_path, monkeypatch):
        import io
        import fitz
        from PIL import Image

        pdf = tmp_path / "badembed.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 50), "text")
        buf = io.BytesIO()
        Image.new("RGB", (20, 20), "blue").save(buf, format="PNG")
        page.insert_image(fitz.Rect(50, 80, 100, 130), stream=buf.getvalue())
        doc.save(pdf)
        doc.close()

        # 强制 extract_image 抛错，验证异常图片被跳过
        monkeypatch.setattr(
            fitz.Document, "extract_image",
            lambda self, xref: (_ for _ in ()).throw(RuntimeError("bad")),
        )
        result = ingest.ingest_pdf(pdf, FakeStore())
        # 内嵌图跳过，但整页渲染仍入库
        assert result["image"] == 0
        assert result["page"] == 1


class TestIngestPath:
    def test_dispatches_by_extension(self, stub_embed, monkeypatch, tmp_path):
        calls = []
        def fake_pdf(path, store, **kwargs):
            calls.append("pdf")
            return {}
        def fake_img(path, store):
            calls.append("image")
            return {}
        def fake_vid(path, store, **kwargs):
            calls.append("video")
            return {}
        monkeypatch.setattr(ingest, "ingest_pdf", fake_pdf)
        monkeypatch.setattr(ingest, "ingest_image", fake_img)
        monkeypatch.setattr(ingest, "ingest_video", fake_vid)

        store = FakeStore()
        ingest.ingest_path(tmp_path / "a.PDF", store)
        ingest.ingest_path(tmp_path / "b.png", store)
        ingest.ingest_path(tmp_path / "c.mp4", store)
        assert calls == ["pdf", "image", "video"]

    def test_unsupported_extension_raises(self, tmp_path):
        with pytest.raises(ValueError, match="不支持的文件类型"):
            ingest.ingest_path(tmp_path / "a.txt", FakeStore())


class TestSampleFramesReal:
    """用真实视频验证 _sample_frames 的读取循环（不用 mock）。"""

    def test_samples_at_interval(self, tmp_path):
        import cv2
        import numpy as np
        video = tmp_path / "real.mp4"
        fps, seconds = 10, 2
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
        for _ in range(fps * seconds):
            writer.write(np.full((32, 32, 3), 255, dtype=np.uint8))
        writer.release()

        frames, duration = ingest._sample_frames(video, interval=0.5)
        assert len(frames) >= 3
        assert duration == pytest.approx(2.0, abs=0.2)
        assert all(isinstance(im, __import__("PIL").Image.Image) for im, _ in frames)
        assert frames[0][1] == 0.0  # 首帧时间戳为 0
