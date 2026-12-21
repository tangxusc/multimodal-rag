"""全局配置：模型、向量库地址、切分参数都集中在这里，方便改。"""
import os
from pathlib import Path

# Qdrant 运行模式：
#   默认走 OrbStack 里的 Qdrant 服务（http://localhost:6333）
#   设 MMRAG_LOCAL=1 用嵌入式本地模式，数据落盘到 MMRAG_LOCAL_PATH，不需要 Docker
LOCAL_MODE = os.getenv("MMRAG_LOCAL", "0") == "1"
LOCAL_PATH = os.getenv("MMRAG_LOCAL_PATH", str(Path(__file__).resolve().parent.parent / ".qdrant_local"))

# Qdrant 服务地址（OrbStack 里起的容器）
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = "multimodal_rag"
VECTOR_SIZE = 512

# 中文 CLIP：文本和图像共用同一个 512 维向量空间，这是跨模态召回的基础
MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
# 本地模型目录优先（国内网络下从 ModelScope 下载后指向这里，避免联网）
MODEL_PATH = os.getenv("MMRAG_MODEL_PATH", "")
MAX_TEXT_LENGTH = 52  # CLIP 文本编码器长度上限

# 切分 / 抽帧参数
# 中文 CLIP 文本塔上限 52 token，中文按字切 token，留点余量按 45 字符切。
# 切块优先在句末/分句标点断开，避免把数值和单位切开（见 ingest._chunk_text）。
PDF_CHUNK_CHARS = 45
PDF_CHUNK_OVERLAP = 8       # 相邻块携带的字符数上限，用于保留上下文
PDF_RENDER_DPI = 110        # 页面渲染分辨率，用来捕捉公式和图表的视觉信息
VIDEO_FRAME_INTERVAL = 2.0  # 视频每隔几秒抽一帧

TOP_K = 5

# 混合检索：字面召回只做文本块，token 命中数达到门槛才参与融合。
# 精确数值查询以字面覆盖率为主要排序依据，向量相似度作辅助。
LITERAL_MIN_TOKENS = 2
LITERAL_WEIGHT = 0.6      # 命中字面时覆盖率占最终分的比重
VECTOR_WEIGHT = 0.4       # 命中字面时余弦相似度占最终分的比重

# demo 样例数据目录
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"
