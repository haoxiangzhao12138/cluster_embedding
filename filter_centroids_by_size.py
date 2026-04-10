#!/usr/bin/env python3
"""
根据聚类大小过滤聚类中心

使用方法：
    python filter_centroids_by_size.py \
        --centroids ./output/centroids.npy \
        --stats ./output/cluster_stats.json \
        --min-size 100 \
        --output ./output/centroids_filtered.npy
"""

import argparse
import json
import numpy as np
from pathlib import Path


def filter_centroids_by_size(centroids_path, stats_path, min_size, output_path):
    """
    根据聚类大小过滤聚类中心

    Args:
        centroids_path: 聚类中心文件路径
        stats_path: cluster_stats.json文件路径
        min_size: 最小样本数阈值
        output_path: 输出的过滤后的聚类中心路径
    """
    print(f"Loading centroids from {centroids_path}...")
    centroids = np.load(centroids_path)
    n_original = centroids.shape[0]
    print(f"Original centroids: {n_original}")

    print(f"Loading cluster stats from {stats_path}...")
    with open(stats_path, 'r') as f:
        stats = json.load(f)

    cluster_sizes = stats['cluster_sizes']
    print(f"Cluster stats loaded: {len(cluster_sizes)} clusters")

    # 找出样本数>=min_size的聚类
    valid_indices = []
    removed_indices = []

    for cluster_id in range(n_original):
        size = cluster_sizes.get(str(cluster_id), 0)
        if size >= min_size:
            valid_indices.append(cluster_id)
        else:
            removed_indices.append((cluster_id, size))

    n_valid = len(valid_indices)
    n_removed = len(removed_indices)

    print(f"\nFiltering results:")
    print(f"  Clusters with size >= {min_size}: {n_valid}")
    print(f"  Clusters with size < {min_size}: {n_removed}")
    print(f"  Retention rate: {n_valid/n_original*100:.2f}%")

    # 过滤中心
    filtered_centroids = centroids[valid_indices]

    # 保存过滤后的中心
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, filtered_centroids)
    print(f"\nSaved filtered centroids to {output_path}")
    print(f"New shape: {filtered_centroids.shape}")

    # 保存映射关系：旧索引 -> 新索引 (None表示被删除)
    old_to_new = {}
    for new_idx, old_idx in enumerate(valid_indices):
        old_to_new[old_idx] = new_idx

    for old_idx, size in removed_indices:
        old_to_new[old_idx] = None

    map_path = output_path.parent / "filter_map.json"
    with open(map_path, 'w') as f:
        json.dump({
            'old_to_new': old_to_new,
            'n_original': n_original,
            'n_filtered': n_valid,
            'n_removed': n_removed,
            'min_size': min_size,
        }, f, indent=2)
    print(f"Saved mapping to {map_path}")

    # 保存被删除的聚类信息
    removed_info_path = output_path.parent / "removed_clusters.json"
    removed_info = {
        'n_removed': n_removed,
        'min_size_threshold': min_size,
        'removed_clusters': [
            {'cluster_id': cluster_id, 'size': size}
            for cluster_id, size in sorted(removed_indices, key=lambda x: x[1])
        ]
    }
    with open(removed_info_path, 'w') as f:
        json.dump(removed_info, f, indent=2)
    print(f"Saved removed cluster info to {removed_info_path}")

    # 打印一些被删除的聚类示例（最小的20个）
    if n_removed > 0:
        print(f"\nSmallest removed clusters (up to 20):")
        for cluster_id, size in sorted(removed_indices, key=lambda x: x[1])[:20]:
            print(f"  Cluster {cluster_id}: {size} samples")

    # 统计过滤后的样本总数
    total_samples_before = sum(cluster_sizes.get(str(i), 0) for i in range(n_original))
    total_samples_after = sum(cluster_sizes.get(str(i), 0) for i in valid_indices)

    print(f"\nSample statistics:")
    print(f"  Total samples before: {total_samples_before:,}")
    print(f"  Total samples after: {total_samples_after:,}")
    print(f"  Samples removed: {total_samples_before - total_samples_after:,} ({(1-total_samples_after/total_samples_before)*100:.2f}%)")

    return filtered_centroids, old_to_new


def main():
    parser = argparse.ArgumentParser(description='Filter centroids by cluster size')
    parser.add_argument('--centroids', '-c', required=True, help='Path to centroids.npy')
    parser.add_argument('--stats', '-s', required=True, help='Path to cluster_stats.json')
    parser.add_argument('--min-size', type=int, default=100, help='Minimum cluster size to keep')
    parser.add_argument('--output', '-o', required=True, help='Output path for filtered centroids')
    args = parser.parse_args()

    print("=" * 60)
    print("Filter Centroids by Cluster Size")
    print("=" * 60)

    filter_centroids_by_size(
        args.centroids,
        args.stats,
        args.min_size,
        args.output
    )

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
