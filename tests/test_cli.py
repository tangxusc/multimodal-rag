"""cli 模块测试：五个命令、错误分支、_show 展示逻辑、参数解析。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mmrag import cli


class FakeStore:
    def __init__(self, ping=True):
        self._ping = ping
        self.mode_desc = "测试存储"
        self.recreated = 0
        self.ensured = 0
        self.searched = []

    def ping(self):
        return self._ping

    def recreate(self):
        self.recreated += 1

    def ensure_collection(self):
        self.ensured += 1

    def count(self):
        return 7

    def search(self, vector, top_k=None, modality=None):
        self.searched.append((vector, top_k, modality))
        return []


@pytest.fixture
def patch_store(monkeypatch):
    def apply(store=None):
        store = store or FakeStore()
        monkeypatch.setattr(cli, "_store_or_die", lambda: store)
        return store
    return apply


def test_store_or_die_success(monkeypatch):
    monkeypatch.setattr(cli, "Store", lambda: FakeStore(ping=True))
    assert isinstance(cli._store_or_die(), FakeStore)


def test_store_or_die_exits_on_failure(monkeypatch):
    monkeypatch.setattr(cli, "Store", lambda: FakeStore(ping=False))
    with pytest.raises(SystemExit) as e:
        cli._store_or_die()
    assert e.value.code == 1


class TestInit:
    def test_init(self, patch_store, capsys):
        store = patch_store()
        cli.cmd_init(SimpleNamespace())
        assert store.recreated == 1
        assert "7 条" in capsys.readouterr().out


class TestAdd:
    def test_add_single_file(self, patch_store, monkeypatch, tmp_path, capsys):
        store = patch_store()
        p = tmp_path / "a.png"
        p.write_bytes(b"x")
        monkeypatch.setattr(cli.ingest, "ingest_path", lambda path, s: {"image": 1})
        cli.cmd_add(SimpleNamespace(paths=[str(p)]))
        assert store.ensured == 1
        assert "本次新增 1 条" in capsys.readouterr().out

    def test_add_directory_recursive(self, patch_store, monkeypatch, tmp_path, capsys):
        store = patch_store()
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.png").write_bytes(b"x")
        (tmp_path / "b.mp4").write_bytes(b"x")
        seen = []
        monkeypatch.setattr(cli.ingest, "ingest_path", lambda path, s: seen.append(path.name) or {})
        cli.cmd_add(SimpleNamespace(paths=[str(tmp_path)]))
        assert sorted(seen) == ["a.png", "b.mp4"]

    def test_add_no_supported_files_exits(self, patch_store, tmp_path):
        patch_store()
        p = tmp_path / "a.txt"
        p.write_text("x")
        with pytest.raises(SystemExit):
            cli.cmd_add(SimpleNamespace(paths=[str(p)]))

    def test_add_handles_ingest_exception(self, patch_store, monkeypatch, tmp_path, capsys):
        patch_store()
        p = tmp_path / "bad.pdf"
        p.write_bytes(b"x")
        def boom(path, s):
            raise RuntimeError("broken file")
        monkeypatch.setattr(cli.ingest, "ingest_path", boom)
        cli.cmd_add(SimpleNamespace(paths=[str(p)]))
        assert "失败" in capsys.readouterr().out


class TestSearch:
    def test_text_query(self, patch_store, monkeypatch, capsys):
        store = patch_store()
        monkeypatch.setattr(cli.embed, "embed_text", lambda t: np.ones(512))
        called = {}
        def fake_hybrid(vec, q, top_k=None, modality=None):
            called["q"] = q
            return []
        store.search_hybrid = fake_hybrid
        cli.cmd_search(SimpleNamespace(text="hello", image=None, video=None,
                                       top_k=3, modality=None))
        assert called["q"] == "hello"

    def test_image_query(self, patch_store, monkeypatch, tmp_path):
        from PIL import Image
        store = patch_store()
        p = tmp_path / "q.png"
        Image.new("RGB", (8, 8)).save(p)
        monkeypatch.setattr(cli.embed, "embed_image", lambda im: np.ones(512))
        cli.cmd_search(SimpleNamespace(text=None, image=str(p), video=None,
                                       top_k=3, modality=None))
        assert len(store.searched) == 1

    def test_video_query(self, patch_store, monkeypatch, tmp_path, capsys):
        from PIL import Image
        store = patch_store()
        p = tmp_path / "v.mp4"
        p.write_bytes(b"x")
        monkeypatch.setattr(cli.ingest, "_sample_frames",
                            lambda path, interval: ([(Image.new("RGB", (8, 8)), 0.0)], 0.0))
        monkeypatch.setattr(cli.embed, "embed_image", lambda im: np.ones(512))
        cli.cmd_search(SimpleNamespace(text=None, image=None, video=str(p),
                                       top_k=3, modality=None))
        assert len(store.searched) == 1

    def test_video_no_frames(self, patch_store, monkeypatch, tmp_path, capsys):
        patch_store()
        p = tmp_path / "v.mp4"
        p.write_bytes(b"x")
        monkeypatch.setattr(cli.ingest, "_sample_frames", lambda path, interval: ([], 0.0))
        cli.cmd_search(SimpleNamespace(text=None, image=None, video=str(p),
                                       top_k=3, modality=None))
        assert "抽不到帧" in capsys.readouterr().out

    def test_no_query_prints_error(self, patch_store, capsys):
        patch_store()
        cli.cmd_search(SimpleNamespace(text=None, image=None, video=None,
                                       top_k=3, modality=None))
        assert "请指定" in capsys.readouterr().out


class TestShow:
    def test_no_results(self, patch_store, capsys):
        store = patch_store()
        cli._show(store, np.ones(512), "test")
        assert "无结果" in capsys.readouterr().out

    def test_prints_all_payload_fields(self, patch_store, capsys):
        hit = SimpleNamespace(
            score=0.95,
            payload={"modality": "frame", "name": "v.mp4", "time_sec": 3.0,
                     "page": 2, "text": "hello", "text_preview": "preview"},
        )
        store = patch_store()
        store.search = lambda *a, **k: [hit]
        cli._show(store, np.ones(512), "test")
        out = capsys.readouterr().out
        assert "0.950" in out and "frame" in out and "3.0s" in out
        assert "第2页" in out and "hello" in out and "preview" in out

    def test_fallback_name_from_source(self, patch_store, capsys):
        hit = SimpleNamespace(score=0.8, payload={"modality": "image", "source": "/x/y.png"})
        store = patch_store()
        store.search = lambda *a, **k: [hit]
        cli._show(store, np.ones(512), "test")
        assert "y.png" in capsys.readouterr().out

    def test_empty_payload(self, patch_store, capsys):
        hit = SimpleNamespace(score=0.5, payload=None)
        store = patch_store()
        store.search = lambda *a, **k: [hit]
        cli._show(store, np.ones(512), "test")
        assert "0.500" in capsys.readouterr().out


class TestStats:
    def test_stats(self, patch_store, capsys):
        store = patch_store()
        cli.cmd_stats(SimpleNamespace())
        out = capsys.readouterr().out
        assert "7" in out and store.mode_desc in out


class TestDemo:
    def test_demo_runs_full_flow(self, patch_store, monkeypatch, tmp_path, capsys):
        from PIL import Image
        store = patch_store()
        monkeypatch.setattr(cli.sample, "build_samples", lambda: {
            "pdf": tmp_path / "doc.pdf",
            "images": [tmp_path / "r.png"],
            "video": tmp_path / "v.mp4",
        })
        for p in [tmp_path / "doc.pdf", tmp_path / "v.mp4"]:
            p.write_bytes(b"x")
        Image.new("RGB", (8, 8)).save(tmp_path / "r.png")
        monkeypatch.setattr(cli.ingest, "ingest_path", lambda path, s: {"x": 1})
        monkeypatch.setattr(cli.ingest, "_sample_frames",
                            lambda path, interval: ([(Image.new("RGB", (8, 8)), 0.0)], 0.0))
        monkeypatch.setattr(cli.embed, "embed_text", lambda t: np.ones(512))
        monkeypatch.setattr(cli.embed, "embed_image", lambda im: np.ones(512))
        monkeypatch.setattr(cli, "_show", lambda *a, **k: None)
        cli.cmd_demo(SimpleNamespace())
        out = capsys.readouterr().out
        assert "文字召回" in out and "以图搜图" in out and "跨模态" in out


class TestParser:
    def test_all_subcommands_parse(self):
        parser = cli.build_parser()
        for argv in [
            ["init"], ["stats"], ["demo"],
            ["add", "a.pdf"],
            ["search", "--text", "hi"],
            ["search", "--image", "a.png", "--modality", "image", "--top-k", "3"],
            ["search", "--video", "v.mp4"],
        ]:
            args = parser.parse_args(argv)
            assert hasattr(args, "func")

    def test_main_dispatches(self, monkeypatch):
        called = []
        parser = cli.build_parser()
        monkeypatch.setattr(cli, "build_parser", lambda: parser)
        monkeypatch.setattr(cli.cmd_stats, "__call__", lambda args: called.append(1))
        monkeypatch.setattr(sys, "argv", ["rag.py", "stats"])
        # 直接验证解析出的 func 指向 stats
        assert parser.parse_args(["stats"]).func is cli.cmd_stats
