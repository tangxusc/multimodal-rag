"""命令行入口：init / add / search / demo / stats。"""
import argparse
import sys
from pathlib import Path

import numpy as np

from . import config, embed, ingest, sample
from .store import Store


def _store_or_die() -> Store:
    s = Store()
    if not s.ping():
        print(f"[错误] 连不上 Qdrant：{config.QDRANT_URL}")
        print("       先在 OrbStack 里启动：docker compose up -d")
        print("       或改用本地模式：MMRAG_LOCAL=1 python rag.py ...")
        sys.exit(1)
    return s


def cmd_init(args):
    s = _store_or_die()
    s.recreate()
    print(f"[完成] 集合 {config.COLLECTION} 已就绪，当前 {s.count()} 条向量")


def cmd_add(args):
    s = _store_or_die()
    s.ensure_collection()
    paths = []
    for raw in args.paths:
        p = Path(raw)
        if p.is_dir():
            paths.extend([x for x in p.rglob("*") if x.is_file()])
        else:
            paths.append(p)
    supported = []
    for p in paths:
        ext = p.suffix.lower()
        if ext in (ingest.PDF_EXTS | ingest.IMAGE_EXTS | ingest.VIDEO_EXTS):
            supported.append(p)
    if not supported:
        print("[错误] 没有可导入的文件（支持 PDF / 图片 / 视频）")
        sys.exit(1)

    total = 0
    for p in supported:
        print(f"[导入] {p}")
        try:
            result = ingest.ingest_path(p, s)
            total += sum(v for v in result.values() if isinstance(v, int))
            print(f"       -> {result}")
        except Exception as e:
            print(f"       !! 失败：{e}")
    print(f"[完成] 本次新增 {total} 条，库内共 {s.count()} 条")


def cmd_demo(args):
    """一键演示：造素材 -> 导入 -> 三种召回。"""
    s = _store_or_die()
    s.recreate()

    print("\n========== 1. 生成样例并导入 ==========")
    data = sample.build_samples()
    all_paths = [data["pdf"]] + data["images"] + [data["video"]]
    for p in all_paths:
        print(f"[导入] {p.name}")
        result = ingest.ingest_path(Path(p), s)
        print(f"       -> {result}")
    print(f"[完成] 库内共 {s.count()} 条向量\n")

    print("========== 2. 文字召回 ==========")
    _show(s, embed.embed_text("红色圆形 蓝色的正方形"), "文字：'红色圆形 蓝色的正方形'")

    print("\n========== 3. 以图搜图 ==========")
    from PIL import Image
    qimg = Image.open(data["images"][0])  # 红色圆形
    _show(s, embed.embed_image(qimg.resize((224, 224))), "图片：红色圆形")

    print("\n========== 4. 以视频帧召回 ==========")
    frames, _ = ingest._sample_frames(Path(data["video"]), interval=1.0)
    _show(s, embed.embed_image(frames[0][0].resize((224, 224))), "视频：首帧（红色圆）")

    print("\n========== 5. 文字找视频帧（跨模态） ==========")
    _show(s, embed.embed_text("蓝色方形在移动"), "文字：'蓝色方形在移动'")

    print("\n[提示] 样例素材在：", config.SAMPLE_DIR)


def _print_hits(hits, label: str):
    print(f"[查询] {label}")
    if not hits:
        print("       （无结果）")
        return
    for i, h in enumerate(hits, 1):
        p = h.payload or {}
        tag = p.get("modality", "?")
        name = p.get("name", Path(p.get("source", "?")).name)
        extra = ""
        if p.get("page"):
            extra += f" 第{p['page']}页"
        if p.get("time_sec") is not None:
            extra += f" {p['time_sec']}s"
        if p.get("text"):
            extra += f" | {p['text'][:48]}"
        if p.get("text_preview"):
            extra += f" | {p['text_preview'][:48]}"
        sources = getattr(h, "sources", None)
        marker = " (+字面)" if sources and "literal" in sources else ""
        print(f"  {i}. 相似度={h.score:.3f}{marker} [{tag}] {name}{extra}")


def _show(store: Store, vector: np.ndarray, label: str, top_k: int = None, modality: str = None):
    hits = store.search(vector, top_k=top_k, modality=modality)
    _print_hits(hits, label)


def cmd_search(args):
    s = _store_or_die()
    s.ensure_collection()
    if args.text:
        vec = embed.embed_text(args.text)
        hits = s.search_hybrid(vec, args.text, top_k=args.top_k, modality=args.modality)
        _print_hits(hits, f"文字：'{args.text}'")
    elif args.image:
        from PIL import Image
        im = Image.open(args.image)
        vec = embed.embed_image(im.resize((224, 224)))
        _show(s, vec, f"图片：{args.image}", args.top_k, args.modality)
    elif args.video:
        frames, _ = ingest._sample_frames(Path(args.video), interval=1.0)
        if not frames:
            print("[错误] 视频抽不到帧")
            return
        vec = embed.embed_image(frames[0][0].resize((224, 224)))
        _show(s, vec, f"视频首帧：{args.video}", args.top_k, args.modality)
    else:
        print("[错误] 请指定 --text / --image / --video 之一")


def cmd_stats(args):
    s = _store_or_die()
    print(f"[Qdrant] {s.mode_desc}")
    print(f"[集合]   {config.COLLECTION}")
    print(f"[向量数] {s.count()}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mmrag",
        description="多模态 RAG 示例：PDF/图片/视频 向量化入 Qdrant，支持文字/图片/视频召回",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="建/重建向量集合").set_defaults(func=cmd_init)

    p_add = sub.add_parser("add", help="导入 PDF / 图片 / 视频（文件或目录）")
    p_add.add_argument("paths", nargs="+")
    p_add.set_defaults(func=cmd_add)

    p_search = sub.add_parser("search", help="召回：文字 / 图片 / 视频")
    p_search.add_argument("--text", help="用文字查询")
    p_search.add_argument("--image", help="用图片查询（路径）")
    p_search.add_argument("--video", help="用视频首帧查询（路径）")
    p_search.add_argument("--modality", choices=["text", "image", "page", "frame"],
                          help="只召回指定模态")
    p_search.add_argument("--top-k", type=int, default=config.TOP_K)
    p_search.set_defaults(func=cmd_search)

    sub.add_parser("demo", help="一键生成样例并演示三种召回").set_defaults(func=cmd_demo)
    sub.add_parser("stats", help="查看库内向量数").set_defaults(func=cmd_stats)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
