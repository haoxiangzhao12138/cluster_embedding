#!/usr/bin/env python3
"""
合并相似的聚类簇

算法流程：
1. 按照聚类内样本数量排序（从大到小）
2. 从样本数最多的聚类开始，合并相似度超过阈值的簇
3. 保存新的聚类中心

使用方法：
    python merge_similar_clusters.py \
        --centroids ./centroids.npy \
        --stats ./cluster_stats.json \
        --similarity-threshold 0.95 \
        --output-dir ./merged_output \
        --use-gpu
"""

import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 尝试导入torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available, GPU acceleration disabled")


def merge_similar_clusters(centroids_path, stats_path, similarity_threshold, output_dir, use_gpu=False):
    """
    合并相似的聚类

    Args:
        centroids_path: 聚类中心文件路径
        stats_path: 统计信息文件路径
        similarity_threshold: 相似度阈值（余弦相似度，0-1之间）
        output_dir: 输出目录
        use_gpu: 是否使用GPU加速
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 检查GPU可用性
    if use_gpu and not TORCH_AVAILABLE:
        logger.warning("PyTorch not available, falling back to CPU")
        use_gpu = False

    if use_gpu and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        use_gpu = False

    device = 'cuda' if use_gpu else 'cpu'
    logger.info(f"Using device: {device}")

    logger.info("=" * 60)
    logger.info("合并相似聚类")
    logger.info("=" * 60)

    # 1. 加载数据
    logger.info("Step 1/5: 加载数据...")
    centroids = np.load(centroids_path)
    logger.info(f"  加载聚类中心: {centroids.shape[0]} 个聚类, 维度={centroids.shape[1]}")

    with open(stats_path, 'r') as f:
        stats = json.load(f)
    cluster_sizes = {int(k): v for k, v in stats['cluster_sizes'].items()}
    logger.info(f"  加载统计信息: {len(cluster_sizes)} 个聚类")

    n_clusters = centroids.shape[0]
    n_samples = sum(cluster_sizes.values())

    # 2. 归一化聚类中心（计算余弦相似度需要）
    logger.info("Step 2/5: 归一化聚类中心...")
    centroids_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)

    # 如果使用GPU，转换为torch.Tensor
    if use_gpu:
        logger.info("  转换到GPU...")
        centroids_norm_gpu = torch.from_numpy(centroids_norm).float().to(device)
        logger.info(f"  GPU内存占用: {centroids_norm_gpu.element_size() * centroids_norm_gpu.nelement() / 1024**3:.2f} GB")

    # 3. 按样本数排序
    logger.info("Step 3/5: 按样本数排序...")
    sorted_clusters = sorted(
        [(cid, cluster_sizes.get(cid, 0)) for cid in range(n_clusters)],
        key=lambda x: -x[1]  # 降序
    )
    logger.info(f"  最大聚类: ID={sorted_clusters[0][0]}, 样本数={sorted_clusters[0][1]:,}")
    logger.info(f"  最小聚类: ID={sorted_clusters[-1][0]}, 样本数={sorted_clusters[-1][1]:,}")

    # 4. 合并相似聚类
    logger.info(f"Step 4/5: 合并相似聚类（阈值={similarity_threshold}）...")

    # 记录合并信息
    merge_map = {}
    merged_into = {}
    processed = set()
    merge_count = 0

    for idx, (cluster_id, size) in enumerate(tqdm(sorted_clusters, desc="处理聚类")):
        if cluster_id in processed:
            continue

        merge_map[cluster_id] = cluster_id
        merged_into[cluster_id] = []

        # 获取未处理的聚类ID
        remaining_ids = [cid for cid, _ in sorted_clusters[idx+1:] if cid not in processed]

        if not remaining_ids:
            continue

        # 计算相似度（GPU加速）
        if use_gpu:
            with torch.no_grad():
                query_centroid = centroids_norm_gpu[cluster_id:cluster_id+1]  # (1, dim)
                remaining_centroids = centroids_norm_gpu[remaining_ids]  # (n_remaining, dim)
                similarities = torch.mm(query_centroid, remaining_centroids.T)[0]  # (n_remaining,)
                similarities = similarities.cpu().numpy()
        else:
            query_centroid = centroids_norm[cluster_id:cluster_id+1]
            remaining_centroids = centroids_norm[remaining_ids]
            similarities = np.dot(query_centroid, remaining_centroids.T)[0]

        # 找出相似度超过阈值的聚类
        similar_mask = similarities >= similarity_threshold
        similar_ids = [remaining_ids[i] for i in range(len(remaining_ids)) if similar_mask[i]]

        if similar_ids:
            for similar_id in similar_ids:
                merge_map[similar_id] = cluster_id
                merged_into[cluster_id].append(similar_id)
                processed.add(similar_id)
                merge_count += 1

            similar_sizes = [cluster_sizes.get(sid, 0) for sid in similar_ids]
            if idx < 10:  # 只打印前10个合并
                logger.info(f"  聚类 {cluster_id} (样本数={size:,}): 合并了 {len(similar_ids)} 个相似聚类, "
                           f"相似度范围=[{similarities[similar_mask].min():.4f}, {similarities[similar_mask].max():.4f}], "
                           f"新增样本={sum(similar_sizes):,}")

    # 统计合并结果
    kept_clusters = [cid for cid, new_cid in merge_map.items() if cid == new_cid]
    n_kept = len(kept_clusters)
    n_merged = n_clusters - n_kept

    logger.info(f"\n合并统计:")
    logger.info(f"  原始聚类数: {n_clusters:,}")
    logger.info(f"  保留聚类数: {n_kept:,}")
    logger.info(f"  被合并聚类数: {n_merged:,}")
    logger.info(f"  压缩率: {(1 - n_kept/n_clusters)*100:.2f}%")

    # 5. 生成新的聚类中心
    logger.info("Step 5/5: 生成新的聚类中心...")

    # 为保留的聚类重新编号 (0, 1, 2, ...)
    old_to_new_id = {old_id: new_idx for new_idx, old_id in enumerate(sorted(kept_clusters))}

    # 计算新的聚类中心（加权平均）
    new_centroids = []
    new_cluster_sizes = {}

    for new_idx, old_id in enumerate(tqdm(sorted(kept_clusters), desc="计算新中心")):
        # 获取所有被合并到这个聚类的ID（包括自己）
        merged_ids = [old_id] + merged_into.get(old_id, [])

        # 计算加权平均
        total_size = sum(cluster_sizes.get(cid, 0) for cid in merged_ids)

        if total_size == 0:
            # 空聚类，直接使用原中心
            new_centroid = centroids[old_id]
        else:
            # 加权平均
            weighted_sum = np.zeros(centroids.shape[1])
            for cid in merged_ids:
                weight = cluster_sizes.get(cid, 0)
                weighted_sum += centroids[cid] * weight
            new_centroid = weighted_sum / total_size

        new_centroids.append(new_centroid)
        new_cluster_sizes[new_idx] = total_size

    new_centroids = np.array(new_centroids)

    # 6. 保存结果
    logger.info("\n保存结果...")

    # 保存新的聚类中心
    centroids_output = output_dir / "centroids_merged.npy"
    np.save(centroids_output, new_centroids)
    logger.info(f"  ✓ 保存聚类中心: {centroids_output}")
    logger.info(f"    Shape: {new_centroids.shape}")

    # 保存新的统计信息
    new_stats = {
        'n_clusters': n_kept,
        'n_samples': n_samples,
        'n_processes': stats.get('n_processes', 1),
        'cluster_sizes': {str(k): v for k, v in new_cluster_sizes.items()},
        'merge_info': {
            'original_n_clusters': n_clusters,
            'similarity_threshold': similarity_threshold,
            'n_merged': n_merged,
            'compression_rate': (1 - n_kept/n_clusters)
        }
    }

    stats_output = output_dir / "cluster_stats_merged.json"
    with open(stats_output, 'w') as f:
        json.dump(new_stats, f, indent=2)
    logger.info(f"  ✓ 保存统计信息: {stats_output}")

    # 保存映射关系（完整版：old_id -> new_id）
    full_mapping = {str(old_id): old_to_new_id[merge_map[old_id]]
                   for old_id in range(n_clusters)}

    mapping_output = output_dir / "cluster_mapping.json"
    with open(mapping_output, 'w') as f:
        json.dump({
            'old_to_new': full_mapping,
            'n_original': n_clusters,
            'n_merged': n_kept,
            'similarity_threshold': similarity_threshold
        }, f, indent=2)
    logger.info(f"  ✓ 保存映射关系: {mapping_output}")

    # 保存详细的合并信息
    merge_details = []
    for kept_id in sorted(kept_clusters):
        merged_ids = merged_into.get(kept_id, [])
        if merged_ids:
            merge_details.append({
                'kept_cluster_id': kept_id,
                'new_cluster_id': old_to_new_id[kept_id],
                'original_size': cluster_sizes.get(kept_id, 0),
                'merged_from': merged_ids,
                'merged_sizes': [cluster_sizes.get(cid, 0) for cid in merged_ids],
                'total_size': new_cluster_sizes[old_to_new_id[kept_id]]
            })

    merge_details_output = output_dir / "merge_details.json"
    with open(merge_details_output, 'w') as f:
        json.dump(merge_details, f, indent=2)
    logger.info(f"  ✓ 保存合并详情: {merge_details_output}")

    # 7. 打印统计信息
    logger.info("\n" + "=" * 60)
    logger.info("合并完成！")
    logger.info("=" * 60)

    logger.info(f"\n输入文件:")
    logger.info(f"  聚类中心: {centroids_path}")
    logger.info(f"  统计信息: {stats_path}")

    logger.info(f"\n输出文件:")
    logger.info(f"  新聚类中心: {centroids_output}")
    logger.info(f"  新统计信息: {stats_output}")
    logger.info(f"  映射关系: {mapping_output}")
    logger.info(f"  合并详情: {merge_details_output}")

    logger.info(f"\n合并统计:")
    logger.info(f"  原始聚类数: {n_clusters:,}")
    logger.info(f"  合并后聚类数: {n_kept:,}")
    logger.info(f"  减少聚类数: {n_merged:,}")
    logger.info(f"  压缩率: {(1 - n_kept/n_clusters)*100:.2f}%")
    logger.info(f"  相似度阈值: {similarity_threshold}")

    logger.info(f"\n样本统计:")
    logger.info(f"  总样本数: {n_samples:,}")
    logger.info(f"  平均聚类大小（原始）: {n_samples/n_clusters:.1f}")
    logger.info(f"  平均聚类大小（合并后）: {n_samples/n_kept:.1f}")

    # 打印最大的几个合并
    if merge_details:
        merge_details_sorted = sorted(merge_details, key=lambda x: -len(x['merged_from']))
        logger.info(f"\nTop 10 最大合并:")
        for i, detail in enumerate(merge_details_sorted[:10], 1):
            logger.info(f"  {i}. 聚类 {detail['kept_cluster_id']} -> 新ID {detail['new_cluster_id']}: "
                       f"合并了 {len(detail['merged_from'])} 个聚类, "
                       f"样本数 {detail['original_size']:,} -> {detail['total_size']:,}")

    logger.info("\n" + "=" * 60)

    return {
        'n_original': n_clusters,
        'n_merged': n_kept,
        'compression_rate': (1 - n_kept/n_clusters),
        'output_dir': output_dir
    }


def main():
    parser = argparse.ArgumentParser(description='Merge similar clusters')
    parser.add_argument('--centroids', '-c', required=True,
                       help='Path to centroids.npy')
    parser.add_argument('--stats', '-s', required=True,
                       help='Path to cluster_stats.json')
    parser.add_argument('--similarity-threshold', '-t', type=float, default=0.95,
                       help='Similarity threshold for merging (0-1, default: 0.95)')
    parser.add_argument('--output-dir', '-o', required=True,
                       help='Output directory for merged results')
    parser.add_argument('--use-gpu', action='store_true',
                       help='Use GPU acceleration (requires PyTorch and CUDA)')
    args = parser.parse_args()

    # 验证参数
    if not 0 <= args.similarity_threshold <= 1:
        parser.error("similarity-threshold must be between 0 and 1")

    if not Path(args.centroids).exists():
        parser.error(f"Centroids file not found: {args.centroids}")

    if not Path(args.stats).exists():
        parser.error(f"Stats file not found: {args.stats}")

    # 执行合并
    result = merge_similar_clusters(
        args.centroids,
        args.stats,
        args.similarity_threshold,
        args.output_dir,
        use_gpu=args.use_gpu
    )


if __name__ == '__main__':
    main()
