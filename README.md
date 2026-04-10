# Embedding Cluster

基于对比学习的大规模图像 Embedding 聚类工具。

## 功能

- **球面对比学习聚类** - 使用 SigLIP 风格的对比损失进行 K-means 聚类
- **聚类过滤** - 根据聚类大小过滤聚类中心
- **聚类合并** - 合并相似度超过阈值的聚类簇
- **Web 可视化** - 交互式聚类结果浏览，支持以图搜图、以文搜图

## 文件说明

| 文件 | 说明 |
|------|------|
| `cluster_spherical_contrastive.py` | 球面对比学习 K-means 聚类主程序 |
| `filter_centroids_by_size.py` | 根据聚类大小过滤聚类中心 |
| `merge_similar_clusters.py` | 合并相似聚类 |
| `web_viewer.py` | Web 可视化界面 |
| `API_REFERENCE.md` | Web Viewer REST API 文档 |

## 快速开始

### 1. 聚类

```bash
python cluster_spherical_contrastive.py \
    --input-dir ./embeddings \
    --output-dir ./output \
    --n-clusters 50000 \
    --batch-size 65536 \
    --temperature 0.07
```

### 2. 过滤小聚类

```bash
python filter_centroids_by_size.py \
    --centroids ./output/centroids.npy \
    --stats ./output/cluster_stats.json \
    --min-size 100 \
    --output ./output/centroids_filtered.npy
```

### 3. 合并相似聚类

```bash
python merge_similar_clusters.py \
    --centroids ./output/centroids.npy \
    --stats ./output/cluster_stats.json \
    --similarity-threshold 0.95 \
    --output-dir ./merged_output \
    --use-gpu
```

### 4. 可视化

```bash
python web_viewer.py \
    --centroids ./output/centroids.npy \
    --stats ./output/cluster_stats.json \
    --predictions ./output/predictions \
    --port 8080
```

然后访问 http://localhost:8080

## 输入格式

Embedding 文件格式（JSONL）：

```json
{"line_no": 0, "bos_url": "bos://bucket/path/image.jpg", "embedding": "<base64>"}
```

## 输出格式

- `centroids.npy` - 聚类中心向量 (K × D)
- `cluster_stats.json` - 聚类统计信息
- `predictions/` - 分片预测结果

## 依赖

```
torch
numpy
flask
flask-cors
tqdm
tensorboard
```
