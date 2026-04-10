# Web Viewer REST API Reference

> **Base URL**: `${API_BASE_URL}`

---

## 1. 统计信息

### GET /api/stats

获取聚类统计信息。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `sort` | string | `id` | 排序字段: `id` / `size` |
| `order` | string | `asc` | 排序顺序: `asc` / `desc` |
| `limit` | int | 全部 | 返回前 N 个 |

```bash
curl "${API_BASE_URL}/api/stats?sort=size&order=desc&limit=10"
```

```json
{
  "n_clusters": 5000,
  "n_samples": 1000000,
  "clusters": [
    {"cluster_id": 0, "size": 1523},
    {"cluster_id": 1, "size": 982}
  ]
}
```

---

### GET /api/distribution

获取聚类大小分布直方图。

```bash
curl "${API_BASE_URL}/api/distribution"
```

```json
{
  "bins": [0, 100, 200, 300],
  "counts": [150, 230, 180],
  "stats": {
    "mean": 200.5,
    "median": 185.0,
    "std": 120.3,
    "min": 10,
    "max": 5000
  }
}
```

---

## 2. 聚类数据

### GET /api/cluster/{cluster_id}

获取指定聚类的样本。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `limit` | int | 100 | 返回样本数上限 |
| `offset` | int | 0 | 偏移量 |

```bash
curl "${API_BASE_URL}/api/cluster/123?limit=50&offset=0"
```

```json
{
  "cluster_id": 123,
  "total_size": 1500,
  "samples": [
    {"bos_url": "bos://bucket/path/image.jpg", "line_no": 12345}
  ],
  "limit": 50,
  "offset": 0,
  "has_more": true
}
```

---

### GET /api/similar_clusters/{cluster_id}

获取相似聚类。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `top_k` | int | 5 | 返回数量 |

```bash
curl "${API_BASE_URL}/api/similar_clusters/123?top_k=10"
```

```json
{
  "cluster_id": 123,
  "similar_clusters": [
    {"cluster_id": 456, "similarity": 0.9234, "size": 980},
    {"cluster_id": 789, "similarity": 0.8876, "size": 1200}
  ]
}
```

---

## 3. 可视化

### GET /api/centroids_2d

获取聚类中心 2D 投影坐标。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `method` | string | `umap` | 降维方法: `umap` / `tsne` |
| `max_points` | int | 5000 | 最大点数 |

```bash
curl "${API_BASE_URL}/api/centroids_2d?method=umap&max_points=2000"
```

```json
{
  "points": [
    {"cluster_id": 0, "x": 12.34, "y": -5.67, "size": 1523},
    {"cluster_id": 1, "x": 8.91, "y": 3.45, "size": 982}
  ],
  "sampled": true,
  "total_clusters": 10000
}
```

---

## 4. 图片服务

### GET /api/image

获取 BOS 图片。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `url` | string | **必填** | BOS URL |
| `size` | string | `thumbnail` | `thumbnail`(256px) / `full` |

```bash
curl "${API_BASE_URL}/api/image?url=bos://bucket/path/image.jpg&size=thumbnail" -o thumb.jpg
```

**Response**: `image/jpeg`

---

### GET /api/cluster_grid/{cluster_id}

获取聚类 9x9 缩略图网格。

```bash
curl "${API_BASE_URL}/api/cluster_grid/123" -o grid.jpg
```

**Response**: `image/jpeg` (1152x1152)

---

## 5. 多模态检索

### POST /api/search_by_image

以图搜图。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `top_k` | int | 50 | 返回数量 |

**Content-Type**: `multipart/form-data`

```bash
curl -X POST "${API_BASE_URL}/api/search_by_image?top_k=10" \
  -F "image=@/path/to/query.jpg"
```

```python
import requests

with open("query.jpg", "rb") as f:
    resp = requests.post(
        f"{API_BASE_URL}/api/search_by_image",
        params={"top_k": 10},
        files={"image": f}
    )
print(resp.json())
```

```json
{
  "top_clusters": [
    {"cluster_id": 123, "similarity": 0.8542, "size": 1500},
    {"cluster_id": 456, "similarity": 0.7831, "size": 980}
  ],
  "embedding_dim": 1152
}
```

---

### POST /api/search_by_text

以文搜图。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `top_k` | int | 20 | 返回数量 |

**Content-Type**: `application/json`

```bash
curl -X POST "${API_BASE_URL}/api/search_by_text?top_k=20" \
  -H "Content-Type: application/json" \
  -d '{"text": "a photo of a dog"}'
```

```python
import requests

resp = requests.post(
    f"{API_BASE_URL}/api/search_by_text",
    params={"top_k": 20},
    json={"text": "a photo of a dog"}
)
print(resp.json())
```

```json
{
  "top_clusters": [
    {"cluster_id": 789, "similarity": 0.4215, "size": 2300},
    {"cluster_id": 101, "similarity": 0.3876, "size": 1200}
  ],
  "embedding_dim": 1152
}
```

---

## 错误码

| 状态码 | 说明 |
|--------|------|
| 200 | 成功 |
| 400 | 请求参数错误 |
| 500 | 服务器错误 |
