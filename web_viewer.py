#!/usr/bin/env python3
"""
聚类结果可视化 Web 界面 - SQLite版本

使用方法：
    python web_viewer.py \
        --centroids ./output/centroids.npy \
        --stats ./output/cluster_stats.json \
        --database ./output/predictions/clusters.db \
        --port 8080

    然后访问: http://localhost:8080
"""

import argparse
import json
import numpy as np
import sqlite3
import base64
from pathlib import Path
from io import BytesIO
from flask import Flask, render_template, jsonify, request, send_from_directory, Response
from flask_cors import CORS
from urllib.parse import unquote
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 全局变量存储数据
CENTROIDS = None
STATS = None
DATABASE_PATH = None
CENTROIDS_2D = None
CENTROIDS_2D_CACHE = {}  # 缓存不同采样率的2D投影
BOS_CLIENT = None
THUMBNAIL_GRID_CACHE_DIR = None  # 缩略图网格缓存目录
CLUSTER_META_CACHE = {}  # 缓存cluster元数据

# SigLIP2模型相关
SIGLIP_MODEL = None
SIGLIP_PROCESSOR = None
SIGLIP_DEVICE = None


class BceBosClientWrapper:
    """baidubce BOS 客户端的包装，兼容 get_bytes(bos_url) 接口"""

    def __init__(self):
        import os
        from baidubce.bce_client_configuration import BceClientConfiguration
        from baidubce.auth.bce_credentials import BceCredentials
        from baidubce.services.bos.bos_client import BosClient as _BosClient

        ak = os.environ.get('BCE_ACCESS_KEY', os.environ.get('BOS_AK', ''))
        sk = os.environ.get('BCE_SECRET_KEY', os.environ.get('BOS_SK', ''))
        endpoint = os.environ.get('BOS_ENDPOINT', 'http://bj.bcebos.com')

        if not ak or not sk:
            raise ValueError("BOS credentials not found. Set BCE_ACCESS_KEY and BCE_SECRET_KEY env vars.")

        self._config_template = {'ak': ak, 'sk': sk, 'endpoint': endpoint}
        self._clients = {}  # bucket -> BosClient，按需创建

    def _get_client(self, bucket):
        if bucket not in self._clients:
            from baidubce.bce_client_configuration import BceClientConfiguration
            from baidubce.auth.bce_credentials import BceCredentials
            from baidubce.services.bos.bos_client import BosClient as _BosClient

            cfg = self._config_template
            config = BceClientConfiguration(
                credentials=BceCredentials(cfg['ak'], cfg['sk']),
                endpoint=cfg['endpoint'],
            )
            self._clients[bucket] = _BosClient(config)
        return self._clients[bucket]

    @staticmethod
    def _parse_bos_url(bos_url):
        """解析 bos://bucket/key 格式"""
        if not bos_url.startswith('bos://'):
            raise ValueError(f"Invalid bos_url: {bos_url}")
        path = bos_url[len('bos://'):]
        bucket, _, key = path.partition('/')
        return bucket, key

    def get_bytes(self, bos_url, retry=2):
        """从 BOS 下载文件，返回 bytes"""
        bucket, key = self._parse_bos_url(bos_url)
        client = self._get_client(bucket)
        last_err = None
        for attempt in range(retry + 1):
            try:
                content = client.get_object_as_string(bucket, key)
                if isinstance(content, str):
                    return content.encode('latin-1')
                return content
            except Exception as e:
                last_err = e
        raise last_err


def init_bos_client():
    """初始化BOS客户端"""
    global BOS_CLIENT
    try:
        BOS_CLIENT = BceBosClientWrapper()
        logger.info("BOS client initialized successfully (baidubce)")
    except Exception as e:
        logger.warning(f"Failed to initialize BOS client: {e}")
        logger.warning("Image preview will not be available")
        BOS_CLIENT = None


def init_siglip_model(model_path):
    """初始化SigLIP2模型"""
    global SIGLIP_MODEL, SIGLIP_PROCESSOR, SIGLIP_DEVICE

    try:
        import torch
        from transformers import AutoModel, AutoProcessor

        logger.info(f"Loading SigLIP2 model from {model_path}...")

        # 检测可用设备
        if torch.cuda.is_available():
            SIGLIP_DEVICE = "cuda"
            device_map = "auto"
        else:
            SIGLIP_DEVICE = "cpu"
            device_map = None

        logger.info(f"Using device: {SIGLIP_DEVICE}")

        # 加载模型和处理器
        if device_map:
            # 使用device_map需要accelerate
            try:
                SIGLIP_MODEL = AutoModel.from_pretrained(model_path, device_map=device_map).eval()
            except Exception as e:
                if "accelerate" in str(e):
                    logger.warning("accelerate not installed, loading model to CPU first then moving to GPU")
                    SIGLIP_MODEL = AutoModel.from_pretrained(model_path).eval()
                    if SIGLIP_DEVICE == "cuda":
                        SIGLIP_MODEL = SIGLIP_MODEL.to("cuda")
                else:
                    raise
        else:
            SIGLIP_MODEL = AutoModel.from_pretrained(model_path).eval()
            if SIGLIP_DEVICE == "cuda":
                SIGLIP_MODEL = SIGLIP_MODEL.to("cuda")

        SIGLIP_PROCESSOR = AutoProcessor.from_pretrained(model_path)

        logger.info("SigLIP2 model loaded successfully")
        return True

    except Exception as e:
        logger.error(f"Failed to load SigLIP2 model: {e}")
        logger.warning("Image search functionality will not be available")
        SIGLIP_MODEL = None
        SIGLIP_PROCESSOR = None
        SIGLIP_DEVICE = None
        return False


def extract_image_embedding(image_bytes):
    """
    从图片字节提取embedding

    Args:
        image_bytes: 图片的字节数据

    Returns:
        embedding: L2归一化的embedding向量 (numpy array)
    """
    if SIGLIP_MODEL is None or SIGLIP_PROCESSOR is None:
        raise RuntimeError("SigLIP2 model not initialized")

    try:
        import torch
        from PIL import Image

        # 加载图片
        image = Image.open(BytesIO(image_bytes)).convert('RGB')

        # 预处理 - 按照官方示例风格
        inputs = SIGLIP_PROCESSOR(images=[image], return_tensors="pt")

        # 移动到设备
        inputs = {k: v.to(SIGLIP_MODEL.device) for k, v in inputs.items()}

        # 推理 - 获取image features
        with torch.no_grad():
            image_embeddings = SIGLIP_MODEL.get_image_features(**inputs)

        # L2归一化
        image_embeddings = image_embeddings / image_embeddings.norm(p=2, dim=-1, keepdim=True)

        # 转换为numpy
        embedding_np = image_embeddings.cpu().numpy()[0]  # shape: (dim,)

        logger.info(f"Image embedding shape: {embedding_np.shape}, norm: {np.linalg.norm(embedding_np):.6f}")

        return embedding_np

    except Exception as e:
        logger.error(f"Failed to extract embedding: {e}", exc_info=True)
        raise


def extract_text_embedding(text):
    """
    从文本提取embedding

    Args:
        text: 文本字符串

    Returns:
        embedding: L2归一化的embedding向量 (numpy array)
    """
    if SIGLIP_MODEL is None or SIGLIP_PROCESSOR is None:
        raise RuntimeError("SigLIP2 model not initialized")

    try:
        import torch

        # 按照transformers官方pipeline实现：
        # 对于SigLIP模型，使用 padding="max_length", max_length=64, truncation=True
        # 参考：transformers/pipelines/zero_shot_image_classification.py line 169-170
        inputs = SIGLIP_PROCESSOR(
            text=[text],
            return_tensors="pt",
            padding="max_length",
            max_length=64,
            truncation=True
        )

        # 移动到设备
        inputs = {k: v.to(SIGLIP_MODEL.device) for k, v in inputs.items()}

        # 推理 - 获取text features
        with torch.no_grad():
            text_embeddings = SIGLIP_MODEL.get_text_features(**inputs)

        # L2归一化
        text_embeddings = text_embeddings / text_embeddings.norm(p=2, dim=-1, keepdim=True)

        # 转换为numpy
        embedding_np = text_embeddings.cpu().numpy()[0]  # shape: (dim,)

        logger.info(f"Text embedding shape: {embedding_np.shape}, norm: {np.linalg.norm(embedding_np):.6f}")

        return embedding_np

    except Exception as e:
        logger.error(f"Failed to extract text embedding: {e}", exc_info=True)
        raise


def load_data(centroids_path, stats_path, database_path):
    """加载聚类数据"""
    global CENTROIDS, STATS, DATABASE_PATH, CLUSTER_META_CACHE

    logger.info(f"Loading centroids from {centroids_path}...")
    CENTROIDS = np.load(centroids_path)
    logger.info(f"Loaded {CENTROIDS.shape[0]} centroids, dim={CENTROIDS.shape[1]}")

    logger.info(f"Loading stats from {stats_path}...")
    with open(stats_path, 'r') as f:
        STATS = json.load(f)
    logger.info(f"Loaded stats for {len(STATS['cluster_sizes'])} clusters")

    DATABASE_PATH = Path(database_path)
    logger.info(f"Database path: {DATABASE_PATH}")

    # 预加载cluster_meta到缓存
    logger.info("Loading cluster metadata to cache...")
    conn = get_db_connection()
    cursor = conn.execute('SELECT * FROM cluster_meta')
    for row in cursor:
        cluster_id = row[0]
        CLUSTER_META_CACHE[cluster_id] = {
            'cluster_id': row[0],
            'size': row[1],
            'score_mean': row[2],
            'score_std': row[3],
            'score_min': row[4],
            'score_max': row[5],
            'score_p1': row[6],
            'score_p5': row[7],
            'score_p10': row[8],
            'score_p25': row[9],
            'score_p50': row[10],
            'score_p75': row[11],
            'score_p90': row[12],
            'score_p95': row[13],
            'score_p99': row[14],
            'topic': row[15],
            'description': row[16],
            'tags': json.loads(row[17]) if row[17] else []
        }
    conn.close()
    logger.info(f"Loaded metadata for {len(CLUSTER_META_CACHE)} clusters")


def get_db_connection():
    """获取数据库连接"""
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def generate_thumbnail_grid(cluster_id, grid_size=9, thumb_size=256):
    """
    生成单个聚类的缩略图网格

    Args:
        cluster_id: 聚类ID
        grid_size: 网格大小 (9x9)
        thumb_size: 每个缩略图大小 (128x128)

    Returns:
        PIL.Image: 网格图片
    """
    from PIL import Image, ImageDraw, ImageFont

    total_images = grid_size * grid_size

    # 获取聚类样本
    samples = get_cluster_samples(cluster_id, limit=total_images, offset=0)

    # 创建网格图片
    grid_img = Image.new('RGB', (grid_size * thumb_size, grid_size * thumb_size), color=(240, 240, 240))

    if not samples:
        # 空聚类，返回灰色网格
        draw = ImageDraw.Draw(grid_img)
        text = f"Cluster {cluster_id}\nNo samples"
        draw.text((grid_size * thumb_size // 2, grid_size * thumb_size // 2), text,
                 fill=(150, 150, 150), anchor="mm")
        return grid_img

    # 填充网格
    for idx, sample in enumerate(samples):
        if idx >= total_images:
            break

        row = idx // grid_size
        col = idx % grid_size

        try:
            # 从BOS下载图片
            if BOS_CLIENT:
                image_bytes = BOS_CLIENT.get_bytes(sample['bos_url'], retry=1)
                img = Image.open(BytesIO(image_bytes)).convert('RGB')

                # 中心裁剪
                width, height = img.size
                if width > height:
                    left = (width - height) // 2
                    img = img.crop((left, 0, left + height, height))
                else:
                    top = (height - width) // 2
                    img = img.crop((0, top, width, top + width))

                # 缩放到thumb_size
                img = img.resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)

                # 粘贴到网格
                grid_img.paste(img, (col * thumb_size, row * thumb_size))
            else:
                # 无BOS客户端，显示占位符
                pass

        except Exception as e:
            logger.warning(f"Failed to load image for cluster {cluster_id}, sample {idx}: {e}")
            # 出错时显示灰色块
            pass

    return grid_img


def init_thumbnail_grid_cache(cache_dir, n_clusters_to_generate=None):
    """
    初始化缩略图网格缓存

    Args:
        cache_dir: 缓存目录
        n_clusters_to_generate: 生成前N个聚类的网格，None表示全部
    """
    global THUMBNAIL_GRID_CACHE_DIR

    THUMBNAIL_GRID_CACHE_DIR = Path(cache_dir)
    THUMBNAIL_GRID_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Thumbnail grid cache directory: {THUMBNAIL_GRID_CACHE_DIR}")

    # 检查已有缓存
    existing_cache = list(THUMBNAIL_GRID_CACHE_DIR.glob("cluster_*.jpg"))
    logger.info(f"Found {len(existing_cache)} existing thumbnail grids")

    if BOS_CLIENT is None:
        logger.warning("BOS client not available, skipping thumbnail grid generation")
        return

    # 确定要生成的聚类
    cluster_sizes = STATS['cluster_sizes']
    n_clusters = len(cluster_sizes)

    if n_clusters_to_generate is None:
        n_clusters_to_generate = n_clusters
    else:
        n_clusters_to_generate = min(n_clusters_to_generate, n_clusters)

    # 按样本数排序，优先生成大聚类
    sorted_clusters = sorted(
        [(int(k), v) for k, v in cluster_sizes.items()],
        key=lambda x: -x[1]
    )[:n_clusters_to_generate]

    # 检查哪些需要生成
    to_generate = []
    for cluster_id, size in sorted_clusters:
        cache_file = THUMBNAIL_GRID_CACHE_DIR / f"cluster_{cluster_id:04d}.jpg"
        if not cache_file.exists():
            to_generate.append(cluster_id)

    if not to_generate:
        logger.info("All thumbnail grids already cached")
        return

    logger.info(f"Generating {len(to_generate)} thumbnail grids with 64 threads...")

    from tqdm import tqdm
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def generate_and_save_grid(cluster_id):
        """生成并保存单个grid"""
        try:
            cache_file = THUMBNAIL_GRID_CACHE_DIR / f"cluster_{cluster_id:04d}.jpg"
            grid_img = generate_thumbnail_grid(cluster_id)
            grid_img.save(cache_file, 'JPEG', quality=90)
            return True, cluster_id, None
        except Exception as e:
            print(e)
            return False, cluster_id, str(e)

    # 使用64线程并行生成
    success_count = 0
    failed_count = 0

    with ThreadPoolExecutor(max_workers=64) as executor:
        # 提交所有任务
        futures = {executor.submit(generate_and_save_grid, cid): cid for cid in to_generate}

        # 使用tqdm显示进度
        with tqdm(total=len(to_generate), desc="Generating grids") as pbar:
            for future in as_completed(futures):
                success, cluster_id, error = future.result()
                if success:
                    success_count += 1
                else:
                    failed_count += 1
                    logger.error(f"Failed to generate grid for cluster {cluster_id}: {error}")
                pbar.update(1)

    logger.info(f"Thumbnail grid generation complete: {success_count} succeeded, {failed_count} failed")


def compute_centroids_2d(method='umap', n_neighbors=15, max_points=5000):
    """
    计算聚类中心的2D投影（带采样优化）

    Args:
        method: 'umap' or 'tsne'
        n_neighbors: UMAP的邻居数
        max_points: 最大点数，超过则采样（优化渲染性能）

    Returns:
        coords_2d: 2D坐标
        sampled_indices: 采样的索引（如果进行了采样）
    """
    global CENTROIDS_2D_CACHE

    cache_key = f"{method}_{max_points}"
    if cache_key in CENTROIDS_2D_CACHE:
        logger.info(f"Using cached 2D centroids (key={cache_key})")
        return CENTROIDS_2D_CACHE[cache_key]

    n_clusters = CENTROIDS.shape[0]

    # 采样策略：如果聚类数 > max_points，按聚类大小采样
    if n_clusters > max_points:
        logger.info(f"Sampling {max_points} from {n_clusters} centroids (weighted by size)")
        cluster_sizes = STATS['cluster_sizes']
        sizes = np.array([cluster_sizes.get(str(i), 0) for i in range(n_clusters)])

        # 加权采样：大聚类更可能被采样
        probs = sizes / sizes.sum()
        sampled_indices = np.random.choice(n_clusters, size=max_points, replace=False, p=probs)
        sampled_indices = np.sort(sampled_indices)
        centroids_to_reduce = CENTROIDS[sampled_indices]
    else:
        sampled_indices = np.arange(n_clusters)
        centroids_to_reduce = CENTROIDS

    logger.info(f"Computing 2D projection using {method} on {len(centroids_to_reduce)} points...")

    if method == 'umap':
        try:
            from umap import UMAP
            n_neighbors = min(n_neighbors, len(centroids_to_reduce) - 1)
            reducer = UMAP(n_components=2, random_state=42, n_neighbors=n_neighbors)
        except ImportError:
            logger.warning("UMAP not installed, falling back to t-SNE")
            from sklearn.manifold import TSNE
            perplexity = min(30, len(centroids_to_reduce) - 1)
            reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    else:
        from sklearn.manifold import TSNE
        perplexity = min(30, len(centroids_to_reduce) - 1)
        reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)

    coords_2d = reducer.fit_transform(centroids_to_reduce)
    logger.info(f"2D projection computed: shape={coords_2d.shape}")

    result = (coords_2d, sampled_indices)
    CENTROIDS_2D_CACHE[cache_key] = result

    return result


def get_cluster_samples(cluster_id, limit=100, offset=0, mode='random', score_min=None, score_max=None, percentile=None):
    """
    获取指定聚类的样本 (从SQLite读取)

    Args:
        cluster_id: 聚类ID
        limit: 返回样本数上限
        offset: 偏移量（分页）
        mode: 排序模式 'random' | 'score_asc' | 'score_desc' | 'similarity_desc'
        score_min: 最小分数过滤
        score_max: 最大分数过滤
        percentile: 分位数过滤 (如90表示top 10%)

    Returns:
        samples: 样本列表
    """
    conn = get_db_connection()

    # 构建WHERE子句
    where_clauses = ['cluster_id = ?']
    params = [cluster_id]

    # 分数过滤
    if score_min is not None:
        where_clauses.append('score >= ?')
        params.append(score_min)
    if score_max is not None:
        where_clauses.append('score <= ?')
        params.append(score_max)

    # 分位数过滤
    if percentile is not None:
        # 获取该cluster的分位数阈值
        meta = CLUSTER_META_CACHE.get(cluster_id)
        if meta:
            percentile_key = f'score_p{100-percentile}'
            if percentile_key in meta and meta[percentile_key] is not None:
                where_clauses.append('score >= ?')
                params.append(meta[percentile_key])

    where_clause = ' AND '.join(where_clauses)

    # 构建ORDER BY子句
    if mode == 'random':
        order_by = 'RANDOM()'
    elif mode == 'score_asc':
        order_by = 'score ASC'
    elif mode == 'score_desc':
        order_by = 'score DESC'
    elif mode == 'similarity_desc':
        order_by = 'similarity DESC'
    else:
        order_by = 'id ASC'  # 默认按ID排序

    # 查询
    query = f'''
        SELECT id, cluster_id, line_no, bos_url, input_file, similarity, score, data_id, text, image_urls
        FROM samples
        WHERE {where_clause}
        ORDER BY {order_by}
        LIMIT ? OFFSET ?
    '''
    params.extend([limit, offset])

    cursor = conn.execute(query, params)
    samples = []
    for row in cursor:
        image_urls_raw = row['image_urls']
        try:
            image_urls = json.loads(image_urls_raw) if image_urls_raw else []
        except (json.JSONDecodeError, TypeError):
            image_urls = []
        samples.append({
            'id': row['id'],
            'cluster_id': row['cluster_id'],
            'line_no': row['line_no'],
            'bos_url': row['bos_url'],
            'input_file': row['input_file'],
            'similarity': row['similarity'],
            'score': row['score'],
            'data_id': row['data_id'],
            'text': row['text'],
            'image_urls': image_urls,
        })

    conn.close()
    return samples


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/stats')
def api_stats():
    """
    获取聚类统计信息

    Query params:
        sort: 'id', 'size', or 'score' (default: 'size')
        order: 'asc' or 'desc' (default: 'desc')
        limit: 返回前N个聚类 (default: all)
    """
    cluster_sizes = STATS['cluster_sizes']

    sort_by = request.args.get('sort', 'size')
    order = request.args.get('order', 'desc')
    limit = request.args.get('limit', type=int)

    # 构建clusters列表，包含meta信息
    clusters = []
    for cluster_id_str, size in cluster_sizes.items():
        cluster_id = int(cluster_id_str)
        meta = CLUSTER_META_CACHE.get(cluster_id, {})
        clusters.append({
            'cluster_id': cluster_id,
            'size': size,
            'score_mean': meta.get('score_mean'),
            'topic': meta.get('topic', ''),
            'description': meta.get('description', ''),
            'tags': meta.get('tags', [])
        })

    # 排序
    if sort_by == 'size':
        clusters.sort(key=lambda x: x['size'], reverse=(order == 'desc'))
    elif sort_by == 'score':
        # None值放最后
        clusters.sort(key=lambda x: (x['score_mean'] is None, x['score_mean'] or 0), reverse=(order == 'desc'))
    else:  # id
        clusters.sort(key=lambda x: x['cluster_id'], reverse=(order == 'desc'))

    # 限制数量
    if limit:
        clusters = clusters[:limit]

    return jsonify({
        'n_clusters': STATS['n_clusters'],
        'n_samples': STATS['n_samples'],
        'clusters': clusters
    })


@app.route('/api/centroids_2d')
def api_centroids_2d():
    """
    获取2D投影的聚类中心坐标（优化版：支持采样）

    Query params:
        method: 'umap' or 'tsne' (default: 'umap')
        max_points: 最大点数 (default: 5000)

    Returns:
        {
            'points': [{'cluster_id': 0, 'x': ..., 'y': ..., 'size': ...}, ...],
            'sampled': bool,
            'total_clusters': int
        }
    """
    method = request.args.get('method', 'umap')
    max_points = request.args.get('max_points', 5000, type=int)

    coords_2d, sampled_indices = compute_centroids_2d(method=method, max_points=max_points)
    cluster_sizes = STATS['cluster_sizes']

    points = []
    for i, cluster_id in enumerate(sampled_indices):
        size = cluster_sizes.get(str(cluster_id), 0)
        points.append({
            'cluster_id': int(cluster_id),
            'x': float(coords_2d[i, 0]),
            'y': float(coords_2d[i, 1]),
            'size': size
        })

    return jsonify({
        'points': points,
        'sampled': len(sampled_indices) < CENTROIDS.shape[0],
        'total_clusters': CENTROIDS.shape[0]
    })


@app.route('/api/cluster/<int:cluster_id>')
def api_cluster_samples(cluster_id):
    """
    获取指定聚类的样本

    Query params:
        limit: 返回样本数上限 (default: 100)
        offset: 偏移量 (default: 0)
        mode: random | score_asc | score_desc | similarity_desc (default: random)
        score_min: 最小分数过滤 (optional)
        score_max: 最大分数过滤 (optional)
        percentile: 分位数过滤，如90表示top 10% (optional)
    """
    limit = request.args.get('limit', 100, type=int)
    offset = request.args.get('offset', 0, type=int)
    mode = request.args.get('mode', 'random')
    score_min = request.args.get('score_min', type=float)
    score_max = request.args.get('score_max', type=float)
    percentile = request.args.get('percentile', type=int)

    samples = get_cluster_samples(
        cluster_id,
        limit=limit,
        offset=offset,
        mode=mode,
        score_min=score_min,
        score_max=score_max,
        percentile=percentile
    )

    cluster_size = STATS['cluster_sizes'].get(str(cluster_id), 0)

    # 获取cluster元数据
    meta = CLUSTER_META_CACHE.get(cluster_id, {})

    return jsonify({
        'cluster_id': cluster_id,
        'total_size': cluster_size,
        'samples': samples,
        'limit': limit,
        'offset': offset,
        'has_more': (offset + len(samples)) < cluster_size,
        'meta': {
            'score_mean': meta.get('score_mean'),
            'score_min': meta.get('score_min'),
            'score_max': meta.get('score_max'),
            'score_p10': meta.get('score_p10'),
            'score_p25': meta.get('score_p25'),
            'score_p50': meta.get('score_p50'),
            'score_p75': meta.get('score_p75'),
            'score_p90': meta.get('score_p90'),
            'topic': meta.get('topic', ''),
            'description': meta.get('description', ''),
            'tags': meta.get('tags', [])
        }
    })


@app.route('/api/similar_clusters/<int:cluster_id>')
def api_similar_clusters(cluster_id):
    """
    获取与指定聚类最相似的Top K个聚类

    Query params:
        top_k: 返回相似聚类数 (default: 5)

    Returns:
        {
            'cluster_id': int,
            'similar_clusters': [
                {'cluster_id': int, 'similarity': float, 'size': int},
                ...
            ]
        }
    """
    top_k = request.args.get('top_k', 5, type=int)

    if cluster_id >= CENTROIDS.shape[0] or cluster_id < 0:
        return jsonify({'error': 'Invalid cluster_id'}), 400

    # 计算余弦相似度
    # 获取查询聚类的中心向量
    query_centroid = CENTROIDS[cluster_id:cluster_id+1]  # shape: (1, dim)

    # 计算与所有聚类中心的余弦相似度
    # cosine_similarity = (A · B) / (||A|| * ||B||)
    # 先归一化
    query_norm = query_centroid / (np.linalg.norm(query_centroid, axis=1, keepdims=True) + 1e-8)
    centroids_norm = CENTROIDS / (np.linalg.norm(CENTROIDS, axis=1, keepdims=True) + 1e-8)

    # 计算点积（余弦相似度）
    similarities = np.dot(query_norm, centroids_norm.T)[0]  # shape: (n_clusters,)

    # 排除自身
    similarities[cluster_id] = -1

    # 获取Top K
    top_k_indices = np.argsort(similarities)[::-1][:top_k]

    cluster_sizes = STATS['cluster_sizes']
    similar_clusters = []
    for idx in top_k_indices:
        if similarities[idx] > 0:  # 只返回正相似度的
            similar_clusters.append({
                'cluster_id': int(idx),
                'similarity': float(similarities[idx]),
                'size': cluster_sizes.get(str(idx), 0)
            })

    return jsonify({
        'cluster_id': cluster_id,
        'similar_clusters': similar_clusters
    })


@app.route('/api/sample/<int:sample_id>')
def api_sample_detail(sample_id):
    """
    获取单个样本的详细信息

    Returns:
        {
            'sample': {...},
            'prev_id': int | null,
            'next_id': int | null
        }
    """
    conn = get_db_connection()

    # 获取当前样本
    cursor = conn.execute('SELECT * FROM samples WHERE id = ?', (sample_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return jsonify({'error': 'Sample not found'}), 404

    sample = {
        'id': row['id'],
        'cluster_id': row['cluster_id'],
        'line_no': row['line_no'],
        'bos_url': row['bos_url'],
        'input_file': row['input_file'],
        'similarity': row['similarity'],
        'score': row['score'],
        'data_id': row['data_id'],
        'text': row['text'],
        'image_urls': json.loads(row['image_urls']) if row['image_urls'] else [],
    }

    cluster_id = row['cluster_id']

    # 获取上一张（同cluster，id < current_id 的最大id）
    cursor = conn.execute('''
        SELECT id FROM samples
        WHERE cluster_id = ? AND id < ?
        ORDER BY id DESC
        LIMIT 1
    ''', (cluster_id, sample_id))
    prev_row = cursor.fetchone()
    prev_id = prev_row['id'] if prev_row else None

    # 获取下一张（同cluster，id > current_id 的最小id）
    cursor = conn.execute('''
        SELECT id FROM samples
        WHERE cluster_id = ? AND id > ?
        ORDER BY id ASC
        LIMIT 1
    ''', (cluster_id, sample_id))
    next_row = cursor.fetchone()
    next_id = next_row['id'] if next_row else None

    conn.close()

    return jsonify({
        'sample': sample,
        'prev_id': prev_id,
        'next_id': next_id
    })


@app.route('/api/sample/navigate')
def api_sample_navigate():
    """
    按位置导航获取样本（支持筛选和排序）

    Query params:
        cluster_id: 聚类ID
        position: 位置（0-based）
        mode: random | score_asc | score_desc | similarity_desc
        score_min: 最小分数过滤 (optional)
        score_max: 最大分数过滤 (optional)
        percentile: 分位数过滤 (optional)

    Returns:
        {
            'sample': {...},
            'position': int,
            'total': int,
            'prev_available': bool,
            'next_available': bool
        }
    """
    cluster_id = request.args.get('cluster_id', type=int)
    position = request.args.get('position', 0, type=int)
    mode = request.args.get('mode', 'random')
    score_min = request.args.get('score_min', type=float)
    score_max = request.args.get('score_max', type=float)
    percentile = request.args.get('percentile', type=int)

    if not cluster_id:
        return jsonify({'error': 'cluster_id is required'}), 400

    # 获取该样本
    samples = get_cluster_samples(
        cluster_id,
        limit=1,
        offset=position,
        mode=mode,
        score_min=score_min,
        score_max=score_max,
        percentile=percentile
    )

    if not samples:
        return jsonify({'error': 'Sample not found'}), 404

    # 计算总数（需要考虑筛选条件）
    conn = get_db_connection()
    where_clauses = ['cluster_id = ?']
    params = [cluster_id]

    if score_min is not None:
        where_clauses.append('score >= ?')
        params.append(score_min)
    if score_max is not None:
        where_clauses.append('score <= ?')
        params.append(score_max)
    if percentile is not None:
        meta = CLUSTER_META_CACHE.get(cluster_id)
        if meta:
            percentile_key = f'score_p{100-percentile}'
            if percentile_key in meta and meta[percentile_key] is not None:
                where_clauses.append('score >= ?')
                params.append(meta[percentile_key])

    where_clause = ' AND '.join(where_clauses)
    cursor = conn.execute(f'SELECT COUNT(*) FROM samples WHERE {where_clause}', params)
    total = cursor.fetchone()[0]
    conn.close()

    return jsonify({
        'sample': samples[0],
        'position': position,
        'total': total,
        'prev_available': position > 0,
        'next_available': position < total - 1
    })


@app.route('/api/distribution')
def api_distribution():
    """
    获取聚类大小分布（用于直方图）

    Returns:
        {
            'bins': [0, 10, 20, ...],
            'counts': [100, 50, 30, ...]
        }
    """
    cluster_sizes = list(STATS['cluster_sizes'].values())

    # 计算直方图
    n_bins = min(100, len(cluster_sizes) // 10 + 1)
    counts, bin_edges = np.histogram(cluster_sizes, bins=n_bins)

    return jsonify({
        'bins': bin_edges.tolist(),
        'counts': counts.tolist(),
        'stats': {
            'mean': float(np.mean(cluster_sizes)),
            'median': float(np.median(cluster_sizes)),
            'std': float(np.std(cluster_sizes)),
            'min': int(np.min(cluster_sizes)),
            'max': int(np.max(cluster_sizes))
        }
    })


@app.route('/api/image')
def api_image():
    """
    获取BOS图片

    Query params:
        url: BOS URL (e.g., bos://bucket/path/to/image.jpg)
        size: 'thumbnail' or 'full' (default: 'thumbnail')

    Returns:
        Image bytes (JPEG/PNG)
    """
    if BOS_CLIENT is None:
        return jsonify({'error': 'BOS client not initialized'}), 500

    bos_url = request.args.get('url')
    if not bos_url:
        return jsonify({'error': 'Missing url parameter'}), 400

    try:
        # 获取图片字节
        image_bytes = BOS_CLIENT.get_bytes(bos_url, retry=2)

        # 可选：缩略图处理
        size_param = request.args.get('size', 'thumbnail')
        if size_param == 'thumbnail':
            try:
                from PIL import Image
                img = Image.open(BytesIO(image_bytes))

                # 缩略图：最大边256px
                img.thumbnail((256, 256), Image.Resampling.LANCZOS)

                # 转换为JPEG
                output = BytesIO()
                img.convert('RGB').save(output, format='JPEG', quality=85)
                image_bytes = output.getvalue()
            except Exception as e:
                logger.warning(f"Failed to create thumbnail: {e}, using original")

        return Response(image_bytes, mimetype='image/jpeg')

    except Exception as e:
        logger.error(f"Failed to get image from {bos_url}: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/cluster_grid/<int:cluster_id>')
def api_cluster_grid(cluster_id):
    """
    获取聚类的缩略图网格

    Returns:
        JPEG image
    """
    if THUMBNAIL_GRID_CACHE_DIR is None:
        return jsonify({'error': 'Thumbnail grid cache not initialized'}), 500

    cache_file = THUMBNAIL_GRID_CACHE_DIR / f"cluster_{cluster_id:04d}.jpg"

    if cache_file.exists():
        return send_from_directory(THUMBNAIL_GRID_CACHE_DIR, f"cluster_{cluster_id:04d}.jpg", mimetype='image/jpeg')
    else:
        # 实时生成
        try:
            grid_img = generate_thumbnail_grid(cluster_id)
            output = BytesIO()
            grid_img.save(output, 'JPEG', quality=90)
            output.seek(0)

            # 保存到缓存
            grid_img.save(cache_file, 'JPEG', quality=90)

            return Response(output.getvalue(), mimetype='image/jpeg')
        except Exception as e:
            logger.error(f"Failed to generate grid for cluster {cluster_id}: {e}")
            return jsonify({'error': str(e)}), 500


@app.route('/api/search_by_image', methods=['POST'])
def api_search_by_image():
    """
    通过上传图片搜索最相近的聚类

    Request:
        POST body: multipart/form-data with 'image' field

    Query params:
        top_k: 返回前K个聚类 (default: 50)

    Returns:
        {
            'top_clusters': [
                {'cluster_id': int, 'similarity': float, 'size': int},
                ...
            ],
            'embedding_dim': int
        }
    """
    if SIGLIP_MODEL is None:
        return jsonify({'error': 'SigLIP2 model not initialized'}), 500

    # 检查是否有上传的文件
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    top_k = request.args.get('top_k', 50, type=int)

    try:
        # 读取图片字节
        image_bytes = image_file.read()

        # 提取embedding
        logger.info(f"Extracting embedding from uploaded image ({len(image_bytes)} bytes)...")
        embedding = extract_image_embedding(image_bytes)
        logger.info(f"Embedding extracted: shape={embedding.shape}")

        # 归一化聚类中心
        centroids_norm = CENTROIDS / (np.linalg.norm(CENTROIDS, axis=1, keepdims=True) + 1e-8)

        # 计算余弦相似度（点积，因为都已归一化）
        similarities = np.dot(embedding, centroids_norm.T)  # shape: (n_clusters,)

        # 获取Top K（降序排列）
        top_k_indices = np.argsort(similarities)[::-1][:top_k]

        cluster_sizes = STATS['cluster_sizes']
        top_clusters = []
        for idx in top_k_indices:
            top_clusters.append({
                'cluster_id': int(idx),
                'similarity': float(similarities[idx]),
                'size': cluster_sizes.get(str(idx), 0)
            })

        # 显式排序确保结果按相似度降序
        top_clusters.sort(key=lambda x: x['similarity'], reverse=True)

        logger.info(f"Found top {len(top_clusters)} similar clusters")
        if top_clusters:
            logger.info(f"  Top similarity: {top_clusters[0]['similarity']:.4f}, Bottom similarity: {top_clusters[-1]['similarity']:.4f}")

        return jsonify({
            'top_clusters': top_clusters,
            'embedding_dim': len(embedding)
        })

    except Exception as e:
        logger.error(f"Failed to process image: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/search_by_text', methods=['POST'])
def api_search_by_text():
    """
    通过文本搜索最相近的聚类

    Request:
        POST body: JSON with 'text' field

    Query params:
        top_k: 返回前K个聚类 (default: 20)

    Returns:
        {
            'top_clusters': [
                {'cluster_id': int, 'similarity': float, 'size': int},
                ...
            ],
            'embedding_dim': int
        }
    """
    if SIGLIP_MODEL is None:
        return jsonify({'error': 'SigLIP2 model not initialized'}), 500

    # 检查JSON数据
    if not request.json or 'text' not in request.json:
        return jsonify({'error': 'No text provided'}), 400

    text = request.json['text']
    if not text or not text.strip():
        return jsonify({'error': 'Empty text'}), 400

    top_k = request.args.get('top_k', 20, type=int)

    try:
        # 提取text embedding
        logger.info(f"Extracting embedding from text: {text[:100]}...")
        embedding = extract_text_embedding(text)
        logger.info(f"Text embedding extracted: shape={embedding.shape}")

        # 归一化聚类中心
        centroids_norm = CENTROIDS / (np.linalg.norm(CENTROIDS, axis=1, keepdims=True) + 1e-8)

        # 计算余弦相似度
        similarities = np.dot(embedding, centroids_norm.T)  # shape: (n_clusters,)

        # 获取Top K（降序排列）
        top_k_indices = np.argsort(similarities)[::-1][:top_k]

        cluster_sizes = STATS['cluster_sizes']
        top_clusters = []
        for idx in top_k_indices:
            top_clusters.append({
                'cluster_id': int(idx),
                'similarity': float(similarities[idx]),
                'size': cluster_sizes.get(str(idx), 0)
            })

        # 显式排序确保结果按相似度降序
        top_clusters.sort(key=lambda x: x['similarity'], reverse=True)

        logger.info(f"Found top {len(top_clusters)} similar clusters for text query")
        if top_clusters:
            logger.info(f"  Top similarity: {top_clusters[0]['similarity']:.4f}, Bottom similarity: {top_clusters[-1]['similarity']:.4f}")

        return jsonify({
            'top_clusters': top_clusters,
            'embedding_dim': len(embedding)
        })

    except Exception as e:
        logger.error(f"Failed to process text: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description='Clustering Results Web Viewer (SQLite version)')
    parser.add_argument('--centroids', '-c', required=True, help='Path to centroids.npy')
    parser.add_argument('--stats', '-s', required=True, help='Path to cluster_stats.json')
    parser.add_argument('--database', '-d', required=True, help='Path to clusters.db')
    parser.add_argument('--port', type=int, default=8080, help='Port to run server on')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    parser.add_argument('--precompute-2d', nargs='+', type=int, default=[2000, 5000],
                       help='Precompute 2D projections for these sample sizes (default: 2000 5000)')
    parser.add_argument('--dim-reduction', default='umap', choices=['umap', 'tsne'],
                       help='Dimensionality reduction method for precomputation (default: umap)')
    parser.add_argument('--siglip-model', default='/root/paddlejob/workspace/env_run/embedding_cluster/google/siglip2-giant-opt-patch16-384',
                       help='Path to SigLIP2 model (default: ./google/siglip2-giant-opt-patch16-384)')
    parser.add_argument('--disable-siglip', action='store_true',
                       help='Disable SigLIP2 model loading (image search will be unavailable)')
    parser.add_argument('--thumbnail-cache', default='./thumbnail_cache',
                       help='Directory for thumbnail grid cache (default: ./thumbnail_cache)')
    parser.add_argument('--generate-thumbnails', type=int, metavar='N',
                       help='Generate thumbnail grids for top N clusters (default: all)')
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Clustering Results Web Viewer - Initialization (SQLite version)")
    logger.info("=" * 60)

    # 加载数据
    logger.info("Step 1/5: Loading data...")
    load_data(args.centroids, args.stats, args.database)

    # 初始化BOS客户端（用于图片预览）
    logger.info("Step 2/5: Initializing BOS client...")
    init_bos_client()

    # 初始化SigLIP2模型（用于图片搜索）
    if not args.disable_siglip:
        logger.info("Step 3/5: Initializing SigLIP2 model...")
        siglip_success = init_siglip_model(args.siglip_model)
        if not siglip_success:
            logger.warning("SigLIP2 model initialization failed, image search will be disabled")
    else:
        logger.info("Step 3/5: SigLIP2 model disabled by user")

    # 初始化缩略图网格缓存
    logger.info("Step 4/5: Initializing thumbnail grid cache...")
    init_thumbnail_grid_cache(args.thumbnail_cache, n_clusters_to_generate=args.generate_thumbnails)

    # 预计算2D投影
    logger.info("Step 5/5: Precomputing 2D visualizations...")
    n_clusters = CENTROIDS.shape[0]

    # 预计算指定的采样大小
    for max_points in args.precompute_2d:
        if max_points >= n_clusters:
            logger.info(f"  Skipping max_points={max_points} (>= n_clusters={n_clusters})")
            continue

        logger.info(f"  Computing 2D projection with {args.dim_reduction.upper()}, max_points={max_points}...")
        try:
            coords_2d, sampled_indices = compute_centroids_2d(
                method=args.dim_reduction,
                max_points=max_points
            )
            logger.info(f"    ✓ Cached {len(coords_2d)} points")
        except Exception as e:
            logger.error(f"    ✗ Failed: {e}")

    # 如果聚类数不大，也预计算全量
    if n_clusters <= 10000:
        logger.info(f"  Computing full 2D projection (n_clusters={n_clusters})...")
        try:
            coords_2d, sampled_indices = compute_centroids_2d(
                method=args.dim_reduction,
                max_points=n_clusters
            )
            logger.info(f"    ✓ Cached {len(coords_2d)} points")
        except Exception as e:
            logger.error(f"    ✗ Failed: {e}")

    logger.info("=" * 60)
    logger.info("Initialization Complete!")
    logger.info("=" * 60)
    logger.info(f"Loaded: {n_clusters:,} clusters, {STATS['n_samples']:,} samples")
    logger.info(f"Cached 2D projections: {len(CENTROIDS_2D_CACHE)} variants")
    logger.info(f"BOS client: {'Ready' if BOS_CLIENT else 'Not available'}")
    logger.info(f"SigLIP2 model: {'Ready' if SIGLIP_MODEL else 'Not available'}")
    logger.info(f"Database: {DATABASE_PATH}")
    logger.info("=" * 60)
    logger.info(f"Starting server at http://{args.host}:{args.port}")
    logger.info("=" * 60)

    # 启动服务器
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
