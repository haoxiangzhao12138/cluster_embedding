#!/usr/bin/env python3
"""
多进程聚类预测脚本 - SQLite版本

功能：
- 多进程并行处理，每个进程绑定1张GPU
- 按文件分配任务，进程间无需通信
- 输出到SQLite数据库，包含aesthetic_score
- 预计算每个cluster的统计信息

使用方法：
    python predict_cluster.py \
        --data-dir data/embeddings \
        --shengmei-dir data/shengmei \
        --centroids centroids_filtered.npy \
        --output-dir output/predictions \
        --num-workers 8 \
        --batch-size 10000

输出格式：
    output/predictions/
    ├── clusters.db           # SQLite数据库
    ├── cluster_stats.json    # 统计信息
    └── .tmp_worker_*.db      # 临时worker数据库（处理完成后合并删除）
"""

import os
import json
import base64
import argparse
import logging
import time
import sqlite3
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
import multiprocessing as mp
from typing import List, Dict, Tuple, Optional
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [Worker %(process)d] %(message)s'
)
logger = logging.getLogger(__name__)


# ============== 工具函数 ==============

def base64_to_embedding(b64_str: str, dtype=np.float16) -> np.ndarray:
    """从 base64 字符串恢复 embedding"""
    data = base64.b64decode(b64_str)
    return np.frombuffer(data, dtype=dtype)


def load_centroids(centroids_path: str, device: str = 'cuda') -> torch.Tensor:
    """加载聚类中心到GPU"""
    centroids = np.load(centroids_path)
    centroids = torch.from_numpy(centroids).float().to(device)
    # L2归一化
    centroids = F.normalize(centroids, p=2, dim=-1)
    return centroids


def predict_batch(
    embeddings: torch.Tensor,
    centroids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    批量预测聚类分配

    Args:
        embeddings: [batch, dim] 样本embeddings
        centroids: [n_clusters, dim] 聚类中心（已归一化）

    Returns:
        labels: [batch] 聚类标签
        similarities: [batch] 最大相似度
    """
    # L2归一化
    embeddings = F.normalize(embeddings, p=2, dim=-1)

    # 计算余弦相似度 [batch, n_clusters]
    similarities = torch.matmul(embeddings, centroids.t())

    # 获取最大相似度和对应的聚类标签
    max_sim, labels = similarities.max(dim=1)

    return labels, max_sim


# ============== Score索引构建 ==============

def load_score_index_for_part(shengmei_dir: Path, part_name: str) -> Dict[str, float]:
    """
    加载单个part文件的score索引（流式读取，用完即释放）

    Args:
        shengmei_dir: shengmei数据目录
        part_name: part文件名，如 'part-00003'

    Returns:
        score_index: {bos_url: score}
    """
    score_index = {}
    shengmei_file = shengmei_dir / part_name

    if not shengmei_file.exists():
        logger.warning(f"Shengmei file not found: {shengmei_file}")
        return score_index

    try:
        with open(shengmei_file, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    bos_url = data.get('bos_url')
                    score = data.get('aesthetic_score_normalized')

                    if bos_url and score is not None:
                        score_index[bos_url] = float(score)

                except (json.JSONDecodeError, KeyError, ValueError):
                    continue

    except Exception as e:
        logger.warning(f"Failed to read {shengmei_file}: {e}")

    return score_index


# ============== SQLite操作 ==============

def create_worker_db(db_path: Path) -> sqlite3.Connection:
    """创建worker的临时数据库"""
    conn = sqlite3.connect(str(db_path))
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA cache_size=-64000')  # 64MB cache

    # 创建samples表（不创建索引，最后统一创建）
    conn.execute('''
        CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id INTEGER NOT NULL,
            line_no INTEGER,
            bos_url TEXT NOT NULL,
            input_file TEXT,
            similarity REAL,
            score REAL,
            data_id TEXT,
            text TEXT,
            image_urls TEXT
        )
    ''')

    conn.commit()
    return conn


def insert_samples_batch(conn: sqlite3.Connection, samples: List[dict]):
    """批量插入样本"""
    if not samples:
        return

    conn.executemany('''
        INSERT INTO samples (cluster_id, line_no, bos_url, input_file, similarity, score, data_id, text, image_urls)
        VALUES (:cluster_id, :line_no, :bos_url, :input_file, :similarity, :score, :data_id, :text, :image_urls)
    ''', samples)


# ============== Worker处理逻辑 ==============

def process_file(
    file_path: Path,
    centroids: torch.Tensor,
    shengmei_dir: Optional[Path],
    conn: sqlite3.Connection,
    batch_size: int = 10000,
    device: str = 'cuda',
) -> Dict[str, int]:
    """
    处理单个文件

    Args:
        file_path: 输入文件路径
        centroids: 聚类中心 [n_clusters, dim]
        shengmei_dir: shengmei数据目录
        conn: SQLite连接
        batch_size: 批处理大小
        device: GPU设备

    Returns:
        stats: 统计信息
    """
    file_name = file_path.name

    # 加载对应的score索引（只加载这一个part）
    if shengmei_dir is not None:
        logger.info(f"Loading score index for {file_name}...")
        t0_score = time.time()
        score_index = load_score_index_for_part(shengmei_dir, file_name)
        elapsed_score = time.time() - t0_score
        logger.info(f"  Score index loaded: {len(score_index):,} entries, {elapsed_score:.1f}s")
    else:
        score_index = {}

    # 统计
    total_samples = 0
    total_errors = 0
    total_no_score = 0
    cluster_counts = defaultdict(int)

    # 批处理缓存
    batch_embeddings = []
    batch_metadata = []

    # SQLite插入缓存
    insert_buffer = []
    insert_buffer_size = 50000  # 每5万条写入一次

    def flush_batch():
        """处理当前batch"""
        nonlocal batch_embeddings, batch_metadata, total_samples, total_no_score

        if not batch_embeddings:
            return

        # 转换为tensor
        emb_tensor = torch.stack(batch_embeddings).to(device)

        # 预测聚类
        with torch.no_grad():
            labels, similarities = predict_batch(emb_tensor, centroids)

        labels = labels.cpu().numpy()
        similarities = similarities.cpu().numpy()

        # 分配到各聚类
        for i, (meta, label, sim) in enumerate(zip(batch_metadata, labels, similarities)):
            cluster_id = int(label)
            bos_url = meta['bos_url']

            # 查找aesthetic_score
            score = score_index.get(bos_url)
            if score is None:
                total_no_score += 1

            # 构建记录
            record = {
                'cluster_id': cluster_id,
                'line_no': meta['line_no'],
                'bos_url': bos_url,
                'input_file': meta.get('input_file', ''),
                'similarity': float(sim),
                'score': score,
                'data_id': meta.get('data_id', ''),
                'text': meta.get('text', ''),
                'image_urls': meta.get('image_urls', '[]'),
            }

            insert_buffer.append(record)
            cluster_counts[cluster_id] += 1
            total_samples += 1

            # 检查是否需要flush到数据库
            if len(insert_buffer) >= insert_buffer_size:
                flush_to_db()

        # 清空batch缓存
        batch_embeddings.clear()
        batch_metadata.clear()

    def flush_to_db():
        """将缓存写入数据库"""
        nonlocal insert_buffer
        if insert_buffer:
            insert_samples_batch(conn, insert_buffer)
            conn.commit()
            insert_buffer = []

    # 流式读取文件
    logger.info(f"Processing {file_path}...")
    t0 = time.time()

    with open(file_path, 'r') as f:
        for line_idx, line in enumerate(f):
            try:
                data = json.loads(line.strip())

                # 跳过错误样本
                if data.get('error') is not None or data.get('embedding') is None:
                    total_errors += 1
                    continue

                # 解析embedding
                emb = base64_to_embedding(data['embedding'], dtype=np.float16)
                emb_tensor = torch.from_numpy(emb).float()

                # 元数据
                meta = {
                    'line_no': data['line_no'],
                    'bos_url': data['bos_url'],
                    'input_file': data.get('input_file', file_name),
                    'data_id': data.get('data_id', ''),
                    'text': data.get('text', ''),
                    'image_urls': json.dumps(data.get('image_urls', []), ensure_ascii=False),
                }

                batch_embeddings.append(emb_tensor)
                batch_metadata.append(meta)

                # 达到batch_size时处理
                if len(batch_embeddings) >= batch_size:
                    flush_batch()

                    # 打印进度
                    if total_samples % 100000 == 0:
                        elapsed = time.time() - t0
                        speed = total_samples / elapsed
                        logger.info(f"  {file_name}: {total_samples:,} samples, {speed:.0f} samples/s")

            except (json.JSONDecodeError, KeyError, ValueError) as e:
                total_errors += 1
                continue

    # 处理剩余的batch
    flush_batch()

    # 写入剩余的缓存
    flush_to_db()

    elapsed = time.time() - t0
    speed = total_samples / elapsed if elapsed > 0 else 0

    logger.info(f"  {file_name} done: {total_samples:,} samples, {total_errors:,} errors, "
                f"{total_no_score:,} no_score, {elapsed:.1f}s ({speed:.0f}/s)")

    return {
        'file': file_name,
        'total_samples': total_samples,
        'total_errors': total_errors,
        'total_no_score': total_no_score,
        'cluster_counts': dict(cluster_counts),
    }


def worker_fn(
    worker_id: int,
    gpu_id: int,
    file_list: List[Path],
    centroids_path: str,
    shengmei_dir: Optional[Path],
    output_dir: Path,
    batch_size: int,
    stats_dir: Path,
    shared_sample_count=None,
    shared_file_count=None,
):
    """
    Worker进程主函数

    Args:
        worker_id: Worker ID
        gpu_id: 绑定的GPU ID
        file_list: 要处理的文件列表
        centroids_path: 聚类中心文件路径
        shengmei_dir: shengmei数据目录（每个文件处理时按需加载score）
        output_dir: 输出目录
        batch_size: 批处理大小
        stats_dir: 统计文件输出目录
    """
    # 设置CUDA设备
    device = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)

    logger.info(f"Worker {worker_id} started on GPU {gpu_id}, {len(file_list)} files to process")

    # 加载聚类中心
    logger.info(f"Worker {worker_id}: Loading centroids to GPU {gpu_id}...")
    centroids = load_centroids(centroids_path, device=device)
    logger.info(f"Worker {worker_id}: Centroids loaded, shape={centroids.shape}")

    # 创建worker的临时数据库
    worker_db_path = output_dir / f".tmp_worker_{worker_id}.db"
    conn = create_worker_db(worker_db_path)
    logger.info(f"Worker {worker_id}: Created temp DB at {worker_db_path}")

    # 处理文件（每个文件独立加载score索引）
    all_stats = []
    total_cluster_counts = defaultdict(int)
    total_samples = 0
    total_errors = 0
    total_no_score = 0

    for file_path in file_list:
        stats = process_file(
            file_path=file_path,
            centroids=centroids,
            shengmei_dir=shengmei_dir,
            conn=conn,
            batch_size=batch_size,
            device=device,
        )
        all_stats.append(stats)

        # 汇总统计
        total_samples += stats['total_samples']
        total_errors += stats['total_errors']
        total_no_score += stats['total_no_score']
        for cid, cnt in stats['cluster_counts'].items():
            total_cluster_counts[cid] += cnt

        # 更新共享进度计数器
        if shared_sample_count is not None:
            with shared_sample_count.get_lock():
                shared_sample_count.value += stats['total_samples']
        if shared_file_count is not None:
            with shared_file_count.get_lock():
                shared_file_count.value += 1

    # 关闭数据库
    conn.close()

    # 保存worker统计到临时文件
    worker_stats = {
        'worker_id': worker_id,
        'db_path': str(worker_db_path),
        'total_samples': total_samples,
        'total_errors': total_errors,
        'total_no_score': total_no_score,
        'cluster_counts': dict(total_cluster_counts),
    }
    stats_file = stats_dir / f"worker_{worker_id}_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(worker_stats, f)

    logger.info(f"Worker {worker_id}: All files processed, stats saved to {stats_file}")
    return all_stats


# ============== 合并与统计 ==============

def merge_worker_dbs(output_dir: Path, stats_dir: Path, n_clusters: int) -> dict:
    """
    合并所有worker的数据库，计算统计信息

    Args:
        output_dir: 输出目录
        stats_dir: worker统计文件目录
        n_clusters: 聚类总数

    Returns:
        merged_stats: 合并后的统计
    """
    logger.info("=" * 60)
    logger.info("Merging worker databases...")
    logger.info("=" * 60)

    # 读取所有worker的统计
    worker_stats_files = sorted(stats_dir.glob('worker_*_stats.json'))
    worker_db_paths = []
    total_samples = 0
    total_errors = 0
    total_no_score = 0
    cluster_sizes = defaultdict(int)

    for stats_file in worker_stats_files:
        with open(stats_file, 'r') as f:
            worker_stats = json.load(f)

        worker_db_paths.append(worker_stats['db_path'])
        total_samples += worker_stats['total_samples']
        total_errors += worker_stats['total_errors']
        total_no_score += worker_stats['total_no_score']

        for cid, cnt in worker_stats['cluster_counts'].items():
            cluster_sizes[int(cid)] += cnt

        logger.info(f"  Loaded {stats_file.name}: {worker_stats['total_samples']:,} samples")

    # 创建最终数据库
    final_db_path = output_dir / 'clusters.db'
    if final_db_path.exists():
        final_db_path.unlink()

    logger.info(f"Creating final database: {final_db_path}")

    conn = sqlite3.connect(str(final_db_path))
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA synchronous=NORMAL')
    conn.execute('PRAGMA cache_size=-256000')  # 256MB cache

    # 创建表结构
    conn.execute('''
        CREATE TABLE samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cluster_id INTEGER NOT NULL,
            line_no INTEGER,
            bos_url TEXT NOT NULL,
            input_file TEXT,
            similarity REAL,
            score REAL,
            data_id TEXT,
            text TEXT,
            image_urls TEXT
        )
    ''')

    conn.execute('''
        CREATE TABLE cluster_meta (
            cluster_id INTEGER PRIMARY KEY,
            size INTEGER,
            score_mean REAL,
            score_std REAL,
            score_min REAL,
            score_max REAL,
            score_p1 REAL,
            score_p5 REAL,
            score_p10 REAL,
            score_p25 REAL,
            score_p50 REAL,
            score_p75 REAL,
            score_p90 REAL,
            score_p95 REAL,
            score_p99 REAL,
            topic TEXT,
            description TEXT,
            tags TEXT
        )
    ''')

    conn.commit()

    # 合并worker数据库
    logger.info("Merging data from worker databases...")
    t0 = time.time()

    for i, worker_db_path in enumerate(worker_db_paths):
        logger.info(f"  Merging {worker_db_path}...")

        # 使用ATTACH合并
        conn.execute(f"ATTACH DATABASE '{worker_db_path}' AS worker_db")
        conn.execute('''
            INSERT INTO samples (cluster_id, line_no, bos_url, input_file, similarity, score, data_id, text, image_urls)
            SELECT cluster_id, line_no, bos_url, input_file, similarity, score, data_id, text, image_urls FROM worker_db.samples
        ''')
        conn.commit()
        conn.execute("DETACH DATABASE worker_db")

        logger.info(f"    Merged worker {i}")

    elapsed = time.time() - t0
    logger.info(f"Data merged in {elapsed:.1f}s")

    # 创建索引
    logger.info("Creating indexes...")
    t0 = time.time()

    conn.execute('CREATE INDEX idx_cluster ON samples(cluster_id)')
    conn.execute('CREATE INDEX idx_cluster_score ON samples(cluster_id, score)')
    conn.commit()

    elapsed = time.time() - t0
    logger.info(f"Indexes created in {elapsed:.1f}s")

    # 计算每个cluster的统计信息
    logger.info("Computing cluster statistics...")
    t0 = time.time()

    # 加载topics信息
    topics_file = output_dir.parent / 'cluster_topics' / 'topics.json'
    topics_data = {}
    if topics_file.exists():
        with open(topics_file, 'r') as f:
            topics_data = json.load(f)
        logger.info(f"  Loaded topics for {len(topics_data)} clusters")

    cluster_ids = sorted(cluster_sizes.keys())

    for cluster_id in cluster_ids:
        # 获取该cluster的所有score
        cursor = conn.execute(
            'SELECT score FROM samples WHERE cluster_id = ? AND score IS NOT NULL',
            (cluster_id,)
        )
        scores = [row[0] for row in cursor]

        if scores:
            scores_arr = np.array(scores)
            percentiles = np.percentile(scores_arr, [1, 5, 10, 25, 50, 75, 90, 95, 99])

            meta = {
                'cluster_id': cluster_id,
                'size': cluster_sizes[cluster_id],
                'score_mean': float(np.mean(scores_arr)),
                'score_std': float(np.std(scores_arr)),
                'score_min': float(np.min(scores_arr)),
                'score_max': float(np.max(scores_arr)),
                'score_p1': float(percentiles[0]),
                'score_p5': float(percentiles[1]),
                'score_p10': float(percentiles[2]),
                'score_p25': float(percentiles[3]),
                'score_p50': float(percentiles[4]),
                'score_p75': float(percentiles[5]),
                'score_p90': float(percentiles[6]),
                'score_p95': float(percentiles[7]),
                'score_p99': float(percentiles[8]),
            }
        else:
            meta = {
                'cluster_id': cluster_id,
                'size': cluster_sizes[cluster_id],
                'score_mean': None,
                'score_std': None,
                'score_min': None,
                'score_max': None,
                'score_p1': None,
                'score_p5': None,
                'score_p10': None,
                'score_p25': None,
                'score_p50': None,
                'score_p75': None,
                'score_p90': None,
                'score_p95': None,
                'score_p99': None,
            }

        # 添加topic信息
        topic_info = topics_data.get(str(cluster_id), {})
        meta['topic'] = topic_info.get('topic', '')
        meta['description'] = topic_info.get('desc', '')
        meta['tags'] = json.dumps(topic_info.get('tags', []), ensure_ascii=False)

        # 插入cluster_meta
        conn.execute('''
            INSERT INTO cluster_meta VALUES (
                :cluster_id, :size, :score_mean, :score_std, :score_min, :score_max,
                :score_p1, :score_p5, :score_p10, :score_p25, :score_p50,
                :score_p75, :score_p90, :score_p95, :score_p99,
                :topic, :description, :tags
            )
        ''', meta)

        if (cluster_id + 1) % 1000 == 0:
            conn.commit()
            logger.info(f"    Processed {cluster_id + 1} clusters")

    conn.commit()
    elapsed = time.time() - t0
    logger.info(f"Cluster statistics computed in {elapsed:.1f}s")

    # 关闭数据库
    conn.close()

    # 生成cluster_stats.json
    cluster_sizes_str = {str(k): v for k, v in cluster_sizes.items()}

    merged_stats = {
        'n_clusters': n_clusters,
        'n_samples': total_samples,
        'n_errors': total_errors,
        'n_no_score': total_no_score,
        'cluster_sizes': cluster_sizes_str,
    }

    stats_file = output_dir / 'cluster_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(merged_stats, f, indent=2)

    logger.info(f"Saved cluster_stats.json to {stats_file}")

    # 清理临时文件
    logger.info("Cleaning up temporary files...")
    for worker_db_path in worker_db_paths:
        try:
            Path(worker_db_path).unlink()
            # 清理WAL文件
            wal_path = Path(worker_db_path + '-wal')
            shm_path = Path(worker_db_path + '-shm')
            if wal_path.exists():
                wal_path.unlink()
            if shm_path.exists():
                shm_path.unlink()
        except:
            pass

    for stats_file in worker_stats_files:
        try:
            stats_file.unlink()
        except:
            pass

    return merged_stats


def main():
    parser = argparse.ArgumentParser(description='Multi-process Cluster Prediction with SQLite output')
    parser.add_argument('--data-dir', '-d', required=True, help='Directory with embedding part-* files')
    parser.add_argument('--shengmei-dir', '-m', default=None, help='Directory with shengmei part-* files (optional, scores will be None if not provided)')
    parser.add_argument('--centroids', '-c', required=True, help='Path to centroids.npy')
    parser.add_argument('--output-dir', '-o', required=True, help='Output directory')
    parser.add_argument('--num-workers', '-w', type=int, default=8, help='Number of workers (default: 8)')
    parser.add_argument('--batch-size', '-b', type=int, default=10000, help='Batch size (default: 10000)')
    parser.add_argument('--gpus', type=str, default=None, help='Comma-separated GPU IDs (default: 0,1,...,num_workers-1)')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    shengmei_dir = Path(args.shengmei_dir) if args.shengmei_dir else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建临时统计目录
    stats_dir = output_dir / '.tmp_stats'
    stats_dir.mkdir(parents=True, exist_ok=True)

    # 获取聚类数量
    centroids = np.load(args.centroids)
    n_clusters = centroids.shape[0]
    logger.info(f"Loaded centroids: {n_clusters} clusters, {centroids.shape[1]} dims")
    del centroids  # 释放内存，worker会自己加载

    # 获取文件列表
    files = sorted(data_dir.glob('part-*'))
    if not files:
        logger.error(f"No part-* files found in {data_dir}")
        return

    logger.info("=" * 60)
    logger.info("Multi-process Cluster Prediction (SQLite version)")
    logger.info("=" * 60)
    logger.info(f"Data dir: {data_dir}")
    logger.info(f"Shengmei dir: {shengmei_dir or '(not provided, scores will be None)'}")
    logger.info(f"Centroids: {args.centroids}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Num workers: {args.num_workers}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Total files: {len(files)}")

    # 解析GPU列表
    if args.gpus:
        gpu_ids = [int(x) for x in args.gpus.split(',')]
    else:
        gpu_ids = list(range(args.num_workers))

    logger.info(f"GPU IDs: {gpu_ids}")

    # 分配文件到各个worker
    num_workers = min(args.num_workers, len(files))
    file_assignments = [[] for _ in range(num_workers)]

    for i, f in enumerate(files):
        file_assignments[i % num_workers].append(f)

    for i, assigned in enumerate(file_assignments):
        logger.info(f"  Worker {i}: {len(assigned)} files")

    # 启动多进程
    logger.info("Starting workers...")
    t0 = time.time()

    # 共享进度计数器
    shared_sample_count = mp.Value('q', 0)  # long long
    shared_file_count = mp.Value('i', 0)
    total_files = len(files)

    processes = []
    for worker_id in range(num_workers):
        gpu_id = gpu_ids[worker_id % len(gpu_ids)]
        p = mp.Process(
            target=worker_fn,
            args=(
                worker_id,
                gpu_id,
                file_assignments[worker_id],
                args.centroids,
                shengmei_dir,
                output_dir,
                args.batch_size,
                stats_dir,
                shared_sample_count,
                shared_file_count,
            )
        )
        p.start()
        processes.append(p)
        logger.info(f"  Worker {worker_id} started (PID={p.pid}, GPU={gpu_id})")

    # 主进程显示进度条
    from tqdm import tqdm
    pbar = tqdm(total=total_files, desc="Predicting", unit="file")
    last_file_count = 0
    last_sample_count = 0

    while any(p.is_alive() for p in processes):
        cur_files = shared_file_count.value
        cur_samples = shared_sample_count.value
        if cur_files > last_file_count:
            pbar.update(cur_files - last_file_count)
            last_file_count = cur_files
        pbar.set_postfix(samples=f"{cur_samples:,}", refresh=True)
        time.sleep(1)

    # 最终更新
    cur_files = shared_file_count.value
    if cur_files > last_file_count:
        pbar.update(cur_files - last_file_count)
    pbar.set_postfix(samples=f"{shared_sample_count.value:,}", refresh=True)
    pbar.close()

    # 等待所有进程完成
    for p in processes:
        p.join()

    elapsed = time.time() - t0

    logger.info("=" * 60)
    logger.info(f"All workers finished in {elapsed:.1f}s ({elapsed/60:.1f}min)")
    logger.info("=" * 60)

    # 合并数据库并计算统计
    merged_stats = merge_worker_dbs(output_dir, stats_dir, n_clusters)

    # 清理临时目录
    try:
        stats_dir.rmdir()
    except:
        pass

    # 输出总结
    logger.info("=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)
    logger.info(f"Total samples: {merged_stats['n_samples']:,}")
    logger.info(f"Total errors: {merged_stats['n_errors']:,}")
    logger.info(f"Samples without score: {merged_stats['n_no_score']:,}")
    logger.info(f"Total clusters: {merged_stats['n_clusters']:,}")
    logger.info(f"Clusters with data: {len(merged_stats['cluster_sizes']):,}")
    logger.info(f"Output database: {output_dir / 'clusters.db'}")
    logger.info(f"Stats file: {output_dir / 'cluster_stats.json'}")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
