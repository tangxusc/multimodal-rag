"""sample 模块测试：字体回退、三类素材生成。"""
from pathlib import Path

import fitz
from PIL import Image

from mmrag import sample


class TestFont:
    def test_returns_a_font(self):
        f = sample._font(20)
        assert f is not None

    def test_falls_back_when_paths_missing(self, monkeypatch):
        # 让每个候选字体文件都报告不存在，走 load_default 分支
        class FakePath:
            def __init__(self, path):
                pass

            def exists(self):
                return False

        monkeypatch.setattr(sample, "Path", FakePath)
        f = sample._font(20)
        assert f is not None


class TestMakeImages:
    def test_creates_three_images(self, tmp_path):
        paths = sample.make_images(tmp_path)
        assert len(paths) == 3
        assert sorted(p.name for p in paths) == [
            "blue_square.png", "green_triangle.png", "red_circle.png"
        ]
        for p in paths:
            assert p.exists()
            assert Image.open(p).size == (480, 320)


class TestMakePdf:
    def test_creates_pdf_with_text_and_image(self, tmp_path):
        pdf = sample.make_pdf(tmp_path)
        assert pdf.exists()
        doc = fitz.open(pdf)
        text = doc[0].get_text("text")
        doc.close()
        assert "Multimodal RAG Report" in text
        assert "attention" in text.lower()


class TestIoBytes:
    def test_returns_png_bytes(self, tmp_path):
        im = Image.new("RGB", (10, 10), "white")
        data = sample.io_bytes(im)
        assert data.startswith(b"\x89PNG")


class TestMakeVideo:
    def test_creates_video(self, tmp_path):
        video = sample.make_video(tmp_path)
        assert video.exists()
        assert video.stat().st_size > 0


class TestBuildSamples:
    def test_returns_all_paths(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sample.config, "SAMPLE_DIR", tmp_path)
        data = sample.build_samples()
        assert data["pdf"].exists()
        assert len(data["images"]) == 3
        assert data["video"].exists()
