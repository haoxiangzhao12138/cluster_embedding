# Embedding Cluster

大规模图文 Embedding 聚类工具链，支持从 BOS 拉取 Embedding、对比学习聚类训练、全量预测、Web 可视化浏览。

## Pipeline 总览

```
AFS 元数据 + BOS .pt 文件
        │
        ↓  prepare_embeddings.py（多进程+多线程，BOS→JSONL）
JSONL part 文件（embedding=float16 base64）
        │
        ↓  cluster_spherical_contrastive.py（GPU 对比学习训练）
centroids.npy（聚类中心）
        │
        ↓  predict_cluster.py（多进程 GPU 预测，写入 SQLite）
clusters.db + cluster_stats.json
        │
        ↓  web_viewer.py（Flask Web 可视化）
浏览器（聚类浏览 / 散点图 / 图文详情 / 搜索）
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `prepare_embeddings.py` | BOS PT Embedding → JSONL 格式转换（多进程+多线程并行下载） |
| `cluster_spherical_contrastive.py` | 球面对比学习 K-means 聚类训练 |
| `predict_cluster.py` | 多进程 GPU 全量聚类预测，输出 SQLite 数据库 |
| `filter_centroids_by_size.py` | 按聚类大小过滤小聚类 |
| `merge_similar_clusters.py` | 合并余弦相似度过高的聚类 |
| `web_viewer.py` | Web 可视化界面（Flask），支持 BOS 图片代理 |
| `templates/index.html` | 前端单页应用 |
| `run_prepare.sh` | 数据准备启动脚本 |
| `run_cluster.sh` | 训练→预测→可视化一键脚本 |
| `API_REFERENCE.md` | Web Viewer REST API 文档 |

## 快速开始

### 0. 环境准备

```bash
pip install torch numpy flask flask-cors tqdm tensorboard umap-learn scikit-learn bce-python-sdk Pillow
```

### 1. 数据准备（BOS → JSONL）

```bash
export BCE_ACCESS_KEY=your_ak
export BCE_SECRET_KEY=your_sk
export BOS_ENDPOINT=http://bj.bcebos.com

python prepare_embeddings.py \
    --afs-dir /path/to/afs/part-*.json/ \
    --bos-prefix dujingdong/data/embeddings/.../  \
    --bos-bucket bj-copy-secret \
    --output-dir ./data/embeddings/ \
    --num-workers 32 \
    --threads-per-worker 128 \
    --batch-size 1000
```

支持断点续传，中断后重跑自动跳过已完成的 part 文件。

### 2. 聚类训练

```bash
python cluster_spherical_contrastive.py \
    --data-dir ./data/embeddings/ \
    --output ./cluster_output/ \
    --n-clusters 5000 \
    --batch-size 4096 \
    --n-iterations 10000 \
    --num-workers 16
```

### 3. 全量预测

```bash
python predict_cluster.py \
    --data-dir ./data/embeddings/ \
    --centroids ./cluster_output/centroids.npy \
    --output-dir ./predictions/ \
    --num-workers 8
```

`--shengmei-dir` 可选，不传时 score 字段为 None。

### 4. 后处理（可选）

```bash
# 过滤小聚类
python filter_centroids_by_size.py \
    --centroids ./cluster_output/centroids.npy \
    --stats ./predictions/cluster_stats.json \
    --min-size 100

# 合并相似聚类
python merge_similar_clusters.py \
    --centroids ./cluster_output/centroids.npy \
    --stats ./predictions/cluster_stats.json \
    --similarity-threshold 0.95 \
    --use-gpu
```

### 5. 可视化

```bash
python web_viewer.py \
    --centroids ./cluster_output/centroids.npy \
    --stats ./predictions/cluster_stats.json \
    --database ./predictions/clusters.db \
    --host 0.0.0.0 --port 5000
```

浏览器打开 `http://<IP>:5000`。

### 一键运行（训练+预测+可视化）

```bash
bash run_cluster.sh
```

已完成的步骤会自动跳过。

## 输入输出格式

### JSONL 格式（`prepare_embeddings.py` 输出，下游脚本输入）

```json
{
  "line_no": 0,
  "bos_url": "bos://bucket/path/image.jpg",
  "embedding": "<base64编码的float16 4096维向量>",
  "input_file": "part-00000-xxx.json",
  "data_id": "3000000010_xxx_1",
  "text": "图文交错的文本内容...",
  "image_urls": ["bos://...", "bos://..."]
}
```

### 输出

```
cluster_output/
├── centroids.npy          # 聚类中心 [K, 4096] float32
└── model_info.json        # 模型信息

predictions/
├── clusters.db            # SQLite（samples 表 + cluster_meta 表）
└── cluster_stats.json     # 聚类大小统计
```

## 可视化功能

- 聚类列表：按大小/分数/ID排序浏览，显示缩略图网格
- 聚类详情：图片+文本展示，支持分页、按分数/相似度排序筛选
- 2D 散点图：UMAP/t-SNE 降维可视化聚类分布
- 大小分布：直方图展示聚类大小分布
- 以图搜图 / 以文搜图（需加载 SigLIP2 模型）
