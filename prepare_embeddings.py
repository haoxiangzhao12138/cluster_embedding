#!/usr/bin/env python3
"""
Pipeline: BOS PT Embeddings → 兼容 JSONL 格式

从 AFS 扫描 part-*.json 元数据文件，多进程+多线程并发从 BOS 拉取 .pt embedding，
转换为 EmbeddingDataset 兼容的 JSONL 格式输出。

BOS PT 文件内容：JSON 数组，4096 维 float64，已 L2 归一化。
输出格式：每行一个 JSON，embedding 为 float16 base64 编码。

使用方法：
    python prepare_embeddings.py \
        --afs-dir /root/afs_ro/.../801001002500000_2/ \
        --bos-prefix dujingdong/data/embeddings/EB5.0-2025-10-02/1363/801001002500000_2/ \
        --bos-bucket bj-copy-secret \
        --output-dir ./data/embeddings/ \
        --num-workers 8 \
        --threads-per-worker 64 \
        --batch-size 500

输出 JSONL 格式（兼容 EmbeddingDataset）：
    {
        "line_no": 0,
        "bos_url": "bos://bucket/path/image.jpg",
        "embedding": "<base64编码的float16>",
        "input_file": "part-00000-xxx.json",
        "data_id": "3000000010_xxx_1",
        "text": "文本摘要...",
        "image_urls": ["bos://...", "bos://..."]
    }
"""

import os
import json
import base64
import argparse
import logging
import time
import numpy as np
import multiprocessing as mp
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] [Worker %(process)d] %(message)s'
)
logger = logging.getLogger(__name__)


def embedding_to_base64(embedding_f64: list, dtype=np.float16) -> str:
    """将 float64 embedding 列表转为 float16 后 base64 编码"""
    arr = np.array(embedding_f64, dtype=np.float64).astype(dtype)
    return base64.b64encode(arr.tobytes()).decode('ascii')


def extract_metadata(record: dict) -> dict:
    """从 AFS JSON 记录中提取元数据"""
    # 提取 bos_url：取 image_info 中第一张图的 URL
    bos_url = ''
    image_urls = []
    image_info = record.get('image_info', [])
    if isinstance(image_info, list):
        for img in image_info:
            url = img.get('bos_url', '') if isinstance(img, dict) else ''
            if url:
                image_urls.append(url)
        if image_urls:
            bos_url = image_urls[0]

    # 提取文本：拼接 text_list
    text = ''
    text_list = record.get('text_list', [])
    if isinstance(text_list, list):
        parts = []
        for item in text_list:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get('text', ''))
        text = ' '.join(parts)

    return {
        'bos_url': bos_url,
        'image_urls': image_urls,
        'text': text,
    }


def create_bos_client(bucket: str):
    """创建 BOS 客户端"""
    from baidubce.bce_client_configuration import BceClientConfiguration
    from baidubce.auth.bce_credentials import BceCredentials
    from baidubce.services.bos.bos_client import BosClient

    # 从环境变量或默认配置读取凭证
    ak = os.environ.get('BCE_ACCESS_KEY', os.environ.get('BOS_AK', ''))
    sk = os.environ.get('BCE_SECRET_KEY', os.environ.get('BOS_SK', ''))

    if not ak or not sk:
        # 尝试从 ~/.bce/credentials 读取
        cred_path = Path.home() / '.bce' / 'credentials'
        if cred_path.exists():
            with open(cred_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('ak=') or line.startswith('access_key_id='):
                        ak = line.split('=', 1)[1].strip()
                    elif line.startswith('sk=') or line.startswith('secret_access_key='):
                        sk = line.split('=', 1)[1].strip()

    endpoint = os.environ.get('BOS_ENDPOINT', f'https://{bucket}.bcebos.com')

    config = BceClientConfiguration(
        credentials=BceCredentials(ak, sk),
        endpoint=endpoint,
    )
    return BosClient(config)


def fetch_pt_from_bos(bos_client, bucket: str, key: str) -> Optional[list]:
    """
    从 BOS 拉取单个 .pt 文件（JSON 数组格式）

    Returns:
        embedding 列表 (float64)，失败返回 None
    """
    try:
        response = bos_client.get_object_as_string(bucket, key)
        embedding = json.loads(response)
        if isinstance(embedding, list) and len(embedding) > 0:
            return embedding
        return None
    except Exception as e:
        logger.debug(f"BOS fetch failed for {key}: {e}")
        return None


def process_batch(
    bos_client,
    bucket: str,
    bos_prefix: str,
    batch: List[dict],
    threads: int,
) -> List[dict]:
    """
    多线程并行拉取一批 embedding，组装为 JSONL 记录

    Args:
        bos_client: BOS 客户端
        bucket: BOS bucket 名称
        bos_prefix: BOS key 前缀
        batch: [{"data_id": ..., "line_no": ..., "meta": ..., "input_file": ...}, ...]
        threads: 线程数

    Returns:
        JSONL 记录列表
    """
    results = []

    def fetch_one(item):
        data_id = item['data_id']
        key = f"{bos_prefix}{data_id}.pt"
        embedding = fetch_pt_from_bos(bos_client, bucket, key)
        if embedding is None:
            return None
        return {
            'item': item,
            'embedding': embedding,
        }

    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = {executor.submit(fetch_one, item): item for item in batch}
        for future in as_completed(futures):
            result = future.result()
            if result is None:
                continue

            item = result['item']
            embedding = result['embedding']
            meta = item['meta']

            # float64 → float16 → base64
            emb_b64 = embedding_to_base64(embedding)

            # 截断文本
            text = meta['text']
            max_text_len = item.get('max_text_len', 500)
            if len(text) > max_text_len:
                text = text[:max_text_len]

            record = {
                'line_no': item['line_no'],
                'bos_url': meta['bos_url'],
                'embedding': emb_b64,
                'input_file': item['input_file'],
                'data_id': item['data_id'],
                'text': text,
                'image_urls': meta['image_urls'],
            }
            results.append(record)

    return results


def process_afs_file(
    afs_file: Path,
    bos_client,
    bucket: str,
    bos_prefix: str,
    output_dir: Path,
    threads: int,
    batch_size: int,
    max_text_len: int,
) -> dict:
    """
    处理单个 AFS part 文件

    Args:
        afs_file: AFS part-*.json 文件路径
        bos_client: BOS 客户端
        bucket: BOS bucket
        bos_prefix: BOS key 前缀
        output_dir: 输出目录
        threads: 每个 worker 的线程数
        batch_size: 批量拉取大小
        max_text_len: 文本截断长度

    Returns:
        统计信息 dict
    """
    file_name = afs_file.name
    # 输出文件名去掉 .json 后缀，变为 part-00000-xxx 格式（兼容 EmbeddingDataset 的 glob('part-*')）
    output_name = file_name.replace('.json', '') if file_name.endswith('.json') else file_name
    output_file = output_dir / output_name

    total_lines = 0
    total_success = 0
    total_skip = 0
    total_bos_fail = 0

    t0 = time.time()
    logger.info(f"Processing {file_name}...")

    batch = []

    with open(afs_file, 'r') as fin, open(output_file, 'w') as fout:
        for line_idx, line in enumerate(fin):
            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError:
                total_skip += 1
                continue

            total_lines += 1

            data_id = record.get('data_id')
            if not data_id:
                total_skip += 1
                continue

            meta = extract_metadata(record)

            batch.append({
                'data_id': str(data_id),
                'line_no': line_idx,
                'meta': meta,
                'input_file': file_name,
                'max_text_len': max_text_len,
            })

            if len(batch) >= batch_size:
                results = process_batch(bos_client, bucket, bos_prefix, batch, threads)
                for rec in results:
                    fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                total_bos_fail += len(batch) - len(results)
                total_success += len(results)
                batch = []

                if total_lines % 10000 == 0:
                    elapsed = time.time() - t0
                    speed = total_lines / elapsed if elapsed > 0 else 0
                    logger.info(
                        f"  {file_name}: {total_lines:,} lines scanned, "
                        f"{total_success:,} success, {total_bos_fail:,} BOS fail, "
                        f"{speed:.0f} lines/s"
                    )

        # 处理剩余 batch
        if batch:
            results = process_batch(bos_client, bucket, bos_prefix, batch, threads)
            for rec in results:
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            total_bos_fail += len(batch) - len(results)
            total_success += len(results)

    elapsed = time.time() - t0
    speed = total_lines / elapsed if elapsed > 0 else 0

    logger.info(
        f"  {file_name} done: {total_lines:,} lines, {total_success:,} success, "
        f"{total_skip:,} skip, {total_bos_fail:,} BOS fail, "
        f"{elapsed:.1f}s ({speed:.0f} lines/s)"
    )

    return {
        'file': file_name,
        'output': str(output_file),
        'total_lines': total_lines,
        'total_success': total_success,
        'total_skip': total_skip,
        'total_bos_fail': total_bos_fail,
        'elapsed': elapsed,
    }


def worker_fn(
    worker_id: int,
    file_list: List[str],
    bucket: str,
    bos_prefix: str,
    output_dir: str,
    threads: int,
    batch_size: int,
    max_text_len: int,
):
    """Worker 进程主函数"""
    output_dir = Path(output_dir)
    logger.info(f"Worker {worker_id} started, {len(file_list)} files to process")

    # 每个 worker 创建自己的 BOS 客户端
    bos_client = create_bos_client(bucket)

    all_stats = []
    total_success = 0
    total_fail = 0

    for file_path_str in file_list:
        file_path = Path(file_path_str)

        # 断点续传：检查输出文件是否已存在
        file_name = file_path.name
        output_name = file_name.replace('.json', '') if file_name.endswith('.json') else file_name
        output_file = output_dir / output_name

        if output_file.exists() and output_file.stat().st_size > 0:
            logger.info(f"Worker {worker_id}: Skipping {file_name} (output already exists)")
            continue

        stats = process_afs_file(
            afs_file=file_path,
            bos_client=bos_client,
            bucket=bucket,
            bos_prefix=bos_prefix,
            output_dir=output_dir,
            threads=threads,
            batch_size=batch_size,
            max_text_len=max_text_len,
        )
        all_stats.append(stats)
        total_success += stats['total_success']
        total_fail += stats['total_bos_fail']

    logger.info(
        f"Worker {worker_id} finished: {len(all_stats)} files processed, "
        f"{total_success:,} embeddings written, {total_fail:,} BOS failures"
    )
    return all_stats


def main():
    parser = argparse.ArgumentParser(
        description='Convert BOS PT embeddings to JSONL format compatible with EmbeddingDataset'
    )
    parser.add_argument(
        '--afs-dir', required=True,
        help='AFS directory containing part-*.json metadata files'
    )
    parser.add_argument(
        '--bos-prefix', required=True,
        help='BOS key prefix for .pt files (e.g., dujingdong/data/embeddings/.../)'
    )
    parser.add_argument(
        '--bos-bucket', required=True,
        help='BOS bucket name (e.g., bj-copy-secret)'
    )
    parser.add_argument(
        '--output-dir', '-o', required=True,
        help='Output directory for JSONL part files'
    )
    parser.add_argument(
        '--num-workers', '-w', type=int, default=8,
        help='Number of worker processes (default: 8)'
    )
    parser.add_argument(
        '--threads-per-worker', '-t', type=int, default=64,
        help='Threads per worker for BOS downloads (default: 64)'
    )
    parser.add_argument(
        '--batch-size', '-b', type=int, default=500,
        help='Batch size for parallel BOS downloads (default: 500)'
    )
    parser.add_argument(
        '--max-text-len', type=int, default=500,
        help='Max text length to keep (default: 500)'
    )
    parser.add_argument(
        '--max-files', type=int, default=0,
        help='Max number of AFS files to process (0=all, for testing)'
    )
    args = parser.parse_args()

    afs_dir = Path(args.afs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 确保 bos_prefix 以 / 结尾
    bos_prefix = args.bos_prefix
    if not bos_prefix.endswith('/'):
        bos_prefix += '/'

    # 发现 AFS part 文件
    afs_files = sorted(afs_dir.glob('part-*.json'))
    if not afs_files:
        # 也尝试不带 .json 后缀的
        afs_files = sorted(afs_dir.glob('part-*'))
    if not afs_files:
        logger.error(f"No part-* files found in {afs_dir}")
        return

    if args.max_files > 0:
        afs_files = afs_files[:args.max_files]

    logger.info("=" * 60)
    logger.info("BOS PT Embeddings → JSONL Pipeline")
    logger.info("=" * 60)
    logger.info(f"AFS dir: {afs_dir}")
    logger.info(f"BOS bucket: {args.bos_bucket}")
    logger.info(f"BOS prefix: {bos_prefix}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Num workers: {args.num_workers}")
    logger.info(f"Threads per worker: {args.threads_per_worker}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Max text len: {args.max_text_len}")
    logger.info(f"Total AFS files: {len(afs_files)}")

    # 分配文件到 worker
    num_workers = min(args.num_workers, len(afs_files))
    file_assignments = [[] for _ in range(num_workers)]

    for i, f in enumerate(afs_files):
        file_assignments[i % num_workers].append(str(f))

    for i, assigned in enumerate(file_assignments):
        logger.info(f"  Worker {i}: {len(assigned)} files")

    # 启动多进程
    logger.info("Starting workers...")
    t0 = time.time()

    processes = []
    for worker_id in range(num_workers):
        p = mp.Process(
            target=worker_fn,
            args=(
                worker_id,
                file_assignments[worker_id],
                args.bos_bucket,
                bos_prefix,
                str(output_dir),
                args.threads_per_worker,
                args.batch_size,
                args.max_text_len,
            )
        )
        p.start()
        processes.append(p)
        logger.info(f"  Worker {worker_id} started (PID={p.pid})")

    # 等待完成
    for p in processes:
        p.join()

    elapsed = time.time() - t0

    # 统计输出
    output_files = sorted(output_dir.glob('part-*'))
    total_records = 0
    for f in output_files:
        with open(f, 'r') as fp:
            total_records += sum(1 for _ in fp)

    logger.info("=" * 60)
    logger.info("Pipeline Complete")
    logger.info("=" * 60)
    logger.info(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    logger.info(f"Output files: {len(output_files)}")
    logger.info(f"Total records: {total_records:,}")
    logger.info(f"Output dir: {output_dir}")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
