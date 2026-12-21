# 多模态 RAG 示例

一个命令行工具，演示多模态的核心：**PDF/图片/视频统一向量化存进 Qdrant，然后用文字、图片或视频帧去召回**。

关键点只有一个：用中文 CLIP 把文本和图像编码到**同一个 512 维向量空间**。正因为空间统一，才有「文字找图」「图找视频帧」这类跨模态检索。

## 能做什么

| 输入 | 处理方式 | 向量通道 |
|------|----------|----------|
| PDF 正文 | 按字符切块 | 文本编码器 |
| PDF 内嵌图片 | 逐张提取 | 图像编码器 |
| PDF 整页渲染 | 每页渲染成图（抓公式、表格、图表、版面） | 图像编码器 |
| 独立图片 | 整张编码 | 图像编码器 |
| 视频 | 按间隔抽帧，带时间戳 | 图像编码器 |

召回方式：

- `--text`：文字查询，文本走「向量 + 字面」混合召回（精确数值/下标也能命中），图片/视频帧走向量跨模态召回
- `--image`：以图搜图/搜帧
- `--video`：用视频首帧搜相似画面
- `--modality`：限定只召回某一类（text / image / page / frame）

## 环境准备

### 1. 装 Python 依赖

```bash
python3 -m venv .venv
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

### 2. 准备中文 CLIP 模型（约 720MB）

国内直连 HuggingFace 基本下不动，走 ModelScope 最稳：

```bash
.venv/bin/pip install modelscope
.venv/bin/python -c "from modelscope import snapshot_download; snapshot_download('AI-ModelScope/chinese-clip-vit-base-patch16')"
```

把下载目录记下来，运行时用 `MMRAG_MODEL_PATH` 指过去（本示例当前指向）：

```
~/.cache/modelscope/models/AI-ModelScope--chinese-clip-vit-base-patch16/snapshots/master
```

不设这个变量也行，代码会回退到 HuggingFace 名 `OFA-Sys/chinese-clip-vit-base-patch16`，由 transformers 自己找缓存或下载。

### 3. 起 Qdrant（二选一）

**方式 A：服务模式（推荐，用 OrbStack）**

```bash
docker compose up -d
```

国内拉 `qdrant/qdrant` 慢的话，用无需登录的加速源：

```bash
docker pull docker.m.daocloud.io/qdrant/qdrant:latest
docker tag docker.m.daocloud.io/qdrant/qdrant:latest qdrant/qdrant:latest
docker compose up -d
```

**方式 B：本地嵌入模式（不需要 Docker）**

```bash
export MMRAG_LOCAL=1
```

数据存到项目下的 `.qdrant_local/`，功能与服务模式完全一致。本示例的验证就是用这个模式跑通的。

## 一键演示（推荐先看这个）

```bash
.venv/bin/python rag.py demo
```

它会自动做完整链路：

1. 生成样例素材到 `sample_data/`（含公式和图表的 PDF、红/蓝/绿三张图、一段红圆变蓝方的视频）
2. 全部向量化写入 Qdrant
3. 依次演示：文字召回、以图搜图、以视频帧召回、文字跨模态找视频帧

实测输出（本地模式跑通）：

```
========== 3. 以图搜图 ==========
[查询] 图片：红色圆形
  1. 相似度=1.000 [image] red_circle.png
  2. 相似度=0.885 [frame] shapes_motion.mp4 0.0s
  3. 相似度=0.883 [frame] shapes_motion.mp4 2.0s
  4. 相似度=0.817 [image] blue_square.png

========== 5. 文字找视频帧（跨模态） ==========
[查询] 文字：'蓝色方形在移动'
  1. 相似度=0.556 [text] multimodal_report.pdf 第1页
  2. 相似度=0.550 [text] multimodal_report.pdf 第1页
  3. 相似度=0.425 [frame] shapes_motion.mp4 4.0s
  4. 相似度=0.402 [image] blue_square.png
```

注意同名图片/同帧相似度是 1.000，排第一；跨模态查询（文字→图/视频帧）分数天然低一些，但排序方向正确——视频 4.0s 那帧正是蓝色方形阶段。CLIP 对纯色块的语义区分偏弱，换成真实照片/场景图，跨模态效果会明显更好。

## 日常用法

下面每条命令前先设好模型路径（用你自己的实际路径）：

```bash
export MMRAG_MODEL_PATH=~/.cache/modelscope/models/AI-ModelScope--chinese-clip-vit-base-patch16/snapshots/master
```

```bash
# 建/重建集合（会清掉旧数据）
.venv/bin/python rag.py init

# 导入自己的文件，文件或目录都行
.venv/bin/python rag.py add /path/to/report.pdf
.venv/bin/python rag.py add /path/to/photos /path/to/clip.mp4

# 文字召回
.venv/bin/python rag.py search --text "attention 公式"

# 以图搜图
.venv/bin/python rag.py search --image sample_data/red_circle.png

# 用视频首帧搜
.venv/bin/python rag.py search --video sample_data/shapes_motion.mp4

# 只看某一类结果 / 改召回条数
.venv/bin/python rag.py search --text "图表" --modality page --top-k 10

# 查看库内向量数
.venv/bin/python rag.py stats
```

## 目录结构

```
.
├── docker-compose.yml     # Qdrant 服务
├── requirements.txt
├── rag.py                 # 命令行入口
├── mmrag/
│   ├── config.py          # 配置：模型、地址、切分参数
│   ├── embed.py           # 统一编码器（中文 CLIP）
│   ├── store.py           # Qdrant 读写封装
│   ├── ingest.py          # PDF / 图片 / 视频解析与切分
│   ├── sample.py          # 样例素材生成
│   └── cli.py             # 命令定义
├── tests/                 # 71 个 pytest 测试
└── check_coverage.py      # 覆盖率门槛校验（行≥80%，分支≥90%）
```

## 测试

```bash
.venv/bin/python -m pytest
.venv/bin/python check_coverage.py
```

`pytest.ini` 固化了覆盖率配置：行覆盖低于 80% 直接失败；`check_coverage.py` 额外校验分支覆盖不低于 90%（pytest-cov 的 `--cov-fail-under` 只管行覆盖）。

混合召回修复前的覆盖率基线（当时 71 个测试全通过）：

| 模块 | 行覆盖 | 分支覆盖 |
|------|--------|----------|
| cli.py | 97.0% | 97.4% |
| embed.py | 88.1% | 100% |
| ingest.py | 100% | 96.4% |
| sample.py | 97.6% | 100% |
| store.py | 100% | 100% |
| **合计** | **97.0%** | **98.2%** |

测试用假模型替换编码器，不加载 720MB 的真实 CLIP；store 用内存 Qdrant，每个测试独立。

混合召回修复后用真实论文 PDF（`5A03铝合金管轴向压缩失稳形式及影响因素分析_李翀.pdf`）跑过验证：三种写法 `高度 h₀ =14 mm`、`高度h0 = 14 mm`、`压缩试样高度 14 mm` 都把第 2 页含 `压缩试样 高度h0 = 14 mm` 的块召回到第 1 位；修复前分别是第 8、第 12、第 5 位。

## 可调参数

在 `mmrag/config.py` 里改：

- `MODEL_NAME`：换嵌入模型（换模型要重建集合并重新导入）
- `PDF_CHUNK_CHARS` / `PDF_CHUNK_OVERLAP`：PDF 文本切块大小。默认 45 字符并按句/分句切，因为中文 CLIP 文本塔上限 52 token，块太长会把块尾数值截断在向量之外
- `LITERAL_MIN_TOKENS` / `LITERAL_WEIGHT` / `VECTOR_WEIGHT`：字面召回命中门槛与融合权重。文字查询先把 `h₀` 归一化成 `h0` 再匹配，命中字面时按覆盖率主导排序
- `PDF_RENDER_DPI`：页面渲染清晰度，越高公式越清楚但越慢
- `VIDEO_FRAME_INTERVAL`：视频抽帧间隔（秒）
- `TOP_K`：默认召回条数

## 说明

这是**功能演示**，不是生产级 RAG：

- 没有做 OCR，PDF 表单情靠文本层 + 整页渲染图的视觉特征；扫描版 PDF 需要额外补 OCR
- 视频只按固定间隔抽帧，没有做镜头切分或关键帧检测
- 召回到内容后没有接大模型生成答案，只有相似度排序；接 LLM 就是完整的 RAG 了
