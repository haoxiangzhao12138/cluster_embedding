#!/usr/bin/env python3
"""
球面对比学习K-means聚类

核心思想：
- 聚类中心 = 可学习的"类别原型embeddings"（类比SigLIP的文本embeddings）
- 图像embeddings = batch样本
- Loss = SigLIP风格的对比损失
  - 正样本：样本和分配的中心
  - 负样本：样本和其他中心

这实际上是在学习K个"虚拟类别描述"来最好地表征图像空间。
"""

import json
import base64
import argparse
import logging
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

# 设置多进程启动方式
import torch.multiprocessing as mp
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def base64_to_embedding(b64_str: str, dtype=np.float16) -> np.ndarray:
    """从 base64 字符串恢复 embedding"""
    data = base64.b64decode(b64_str)
    return np.frombuffer(data, dtype=dtype)


class EmbeddingDataset(IterableDataset):
    """多文件 Embedding Iterable Dataset，真正的流式加载"""

    def __init__(self, data_dir: Path, max_samples: int = 0, shuffle_files: bool = True):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.max_samples = max_samples
        self.shuffle_files = shuffle_files

        self.files = sorted(self.data_dir.glob('part-*'))
        if not hasattr(EmbeddingDataset, '_logged'):
            logger.info(f"Found {len(self.files)} files in {data_dir}")
            EmbeddingDataset._logged = True

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            files_per_worker = len(self.files) // num_workers
            start_idx = worker_id * files_per_worker
            if worker_id == num_workers - 1:
                end_idx = len(self.files)
            else:
                end_idx = start_idx + files_per_worker
            files_to_process = self.files[start_idx:end_idx]
        else:
            files_to_process = self.files

        if self.shuffle_files:
            files_to_process = list(files_to_process)
            random.shuffle(files_to_process)

        samples_yielded = 0

        for file_path in files_to_process:
            with open(file_path, 'r') as f:
                for line in f:
                    if self.max_samples > 0 and samples_yielded >= self.max_samples:
                        return

                    try:
                        data = json.loads(line.strip())

                        if data.get('error') is not None or data.get('embedding') is None:
                            continue

                        emb = base64_to_embedding(data['embedding'], dtype=np.float16)
                        emb_tensor = torch.from_numpy(emb).float()

                        metadata = {
                            'line_no': data['line_no'],
                            'bos_url': data['bos_url'],
                            'input_file': data.get('input_file', ''),
                        }

                        yield emb_tensor, metadata
                        samples_yielded += 1

                    except (json.JSONDecodeError, KeyError, ValueError) as e:
                        continue


class ContrastiveClusteringModule(nn.Module):
    """
    对比学习聚类模块

    类比：
    - 聚类中心 = 文本embeddings (SigLIP中的可学习"类别原型")
    - 样本embeddings = 图像embeddings
    - Loss = 对比损失（正样本：分配的中心，负样本：其他中心）

    使用CLIP风格的temperature而非SigLIP2的scale/bias，更适合Cross Entropy
    """

    def __init__(self, n_clusters: int, n_features: int, device: str = 'cuda'):
        super().__init__()
        self.n_clusters = n_clusters
        self.n_features = n_features

        # 聚类中心 = 可学习的"类别原型embeddings"
        # 类比SigLIP中的文本embeddings，但这里是参数化的
        self.centroids = nn.Parameter(
            torch.randn(n_clusters, n_features, device=device)
        )

        # 初始化时归一化到球面
        with torch.no_grad():
            self.centroids.data = F.normalize(self.centroids.data, p=2, dim=-1)

    def _project_to_sphere(self):
        """将聚类中心投影到单位球面"""
        with torch.no_grad():
            self.centroids.data = F.normalize(self.centroids.data, p=2, dim=-1)

    def forward(self, x, temperature=0.07, neg_weight=1.0, neg_threshold=None):
        """
        对比学习前向传播（支持调节负样本权重和截断）

        类比SigLIP：
            image_embeds @ text_embeds.T  →  x @ centroids.T
            对角线 = 正样本配对        →  分配的中心
            非对角线 = 负样本           →  其他中心

        Args:
            x: [batch, n_features] - 图像embeddings（已归一化）
            temperature: 温度参数（默认0.07，CLIP标准值）
            neg_weight: 负样本权重（0.0=纯K-means只拉近，1.0=标准对比学习）
            neg_threshold: 负样本相似度截断阈值，只推开相似度>threshold的负样本
                          None表示不截断（默认行为）

        Returns:
            loss: contrastive loss
            labels: 聚类标签
        """
        # 确保在单位球面上
        x = F.normalize(x, p=2, dim=-1)
        centroids = F.normalize(self.centroids, p=2, dim=-1)

        # 计算相似度矩阵 [batch, k]
        similarities = torch.matmul(x, centroids.t())  # [-1, 1]

        # 转换为logits
        logits = similarities / temperature

        # 硬分配：找最相似的中心作为"正样本"
        labels = logits.argmax(dim=1)

        # 根据 neg_weight 计算损失
        if neg_weight >= 1.0:
            if neg_threshold is not None:
                # 截断负样本：只推开相似度 > threshold 的负样本
                # 创建 mask：正样本位置为 True
                batch_size = x.shape[0]
                pos_mask = torch.zeros_like(similarities, dtype=torch.bool)
                pos_mask[torch.arange(batch_size, device=x.device), labels] = True

                # 高相似度负样本 mask（相似度 > threshold 且不是正样本）
                high_sim_neg_mask = (similarities > neg_threshold) & (~pos_mask)

                # 保留：正样本 + 高相似度负样本
                keep_mask = pos_mask | high_sim_neg_mask

                # 把低相似度负样本的 logits 设为负无穷（排除出 softmax）
                masked_logits = logits.masked_fill(~keep_mask, float('-inf'))
                loss = F.cross_entropy(masked_logits, labels)
            else:
                # 标准 Cross Entropy Loss（原始行为）
                loss = F.cross_entropy(logits, labels)
        else:
            # 正样本损失：最大化样本与分配中心的相似度
            pos_sim = similarities[torch.arange(len(labels), device=labels.device), labels]
            pos_loss = -pos_sim.mean()

            if neg_weight > 0:
                if neg_threshold is not None:
                    # 截断负样本的混合损失
                    batch_size = x.shape[0]
                    pos_mask = torch.zeros_like(similarities, dtype=torch.bool)
                    pos_mask[torch.arange(batch_size, device=x.device), labels] = True
                    high_sim_neg_mask = (similarities > neg_threshold) & (~pos_mask)
                    keep_mask = pos_mask | high_sim_neg_mask
                    masked_logits = logits.masked_fill(~keep_mask, float('-inf'))
                    ce_loss = F.cross_entropy(masked_logits, labels)
                else:
                    ce_loss = F.cross_entropy(logits, labels)
                loss = (1 - neg_weight) * pos_loss + neg_weight * ce_loss
            else:
                # 纯 K-means：只拉近，不推开
                loss = pos_loss

        return loss, labels

    def reinitialize_dead_centers(self, batch_data, last_activated, current_iter, threshold):
        """重新初始化长时间未激活的中心"""
        with torch.no_grad():
            inactive_mask = (current_iter - last_activated) > threshold
            n_dead = inactive_mask.sum().item()

            if n_dead == 0:
                return 0

            batch_size = batch_data.shape[0]
            if n_dead > batch_size:
                indices = torch.randint(0, batch_size, (n_dead,), device=batch_data.device)
            else:
                indices = torch.randperm(batch_size, device=batch_data.device)[:n_dead]

            new_centers = batch_data[indices]
            new_centers = F.normalize(new_centers, p=2, dim=-1)
            self.centroids.data[inactive_mask] = new_centers

            logger.info(f"  Reinitialized {n_dead} dead centers from current batch")
            return n_dead

    def initialize_centroids(self, dataloader=None, method='uniform_sphere'):
        """初始化聚类中心"""
        logger.info(f"Initializing centroids with method: {method}")

        if method == 'uniform_sphere':
            with torch.no_grad():
                centroids = torch.randn(
                    self.n_clusters,
                    self.n_features,
                    device=self.centroids.device
                )
                centroids = F.normalize(centroids, p=2, dim=-1)
                self.centroids.data.copy_(centroids)

            logger.info(f"Initialized {self.n_clusters} centroids uniformly on unit sphere")

        elif method == 'kmeans++':
            if dataloader is None:
                raise ValueError("dataloader is required for kmeans++ initialization")

            samples = []
            n_init_samples = max(self.n_clusters * 10, 10000)

            for batch_emb, _ in dataloader:
                batch_emb = F.normalize(batch_emb, p=2, dim=-1)
                samples.append(batch_emb)
                if len(samples) * batch_emb.shape[0] >= n_init_samples:
                    break

            init_data = torch.cat(samples, dim=0)[:n_init_samples]
            centroids = self._kmeans_plusplus_init(init_data)

            with torch.no_grad():
                centroids = F.normalize(centroids, p=2, dim=-1)
                self.centroids.data.copy_(centroids.to(self.centroids.device))

        elif method == 'random_data':
            if dataloader is None:
                raise ValueError("dataloader is required for random_data initialization")

            samples = []
            for batch_emb, _ in dataloader:
                batch_emb = F.normalize(batch_emb, p=2, dim=-1)
                samples.append(batch_emb)
                if len(samples) * batch_emb.shape[0] >= self.n_clusters:
                    break

            init_data = torch.cat(samples, dim=0)
            indices = torch.randperm(init_data.shape[0])[:self.n_clusters]
            centroids = init_data[indices]

            with torch.no_grad():
                centroids = F.normalize(centroids, p=2, dim=-1)
                self.centroids.data.copy_(centroids.to(self.centroids.device))

        with torch.no_grad():
            norms = torch.norm(self.centroids, p=2, dim=-1)
            logger.info(f"Centroid norms after init: mean={norms.mean():.6f}, "
                       f"min={norms.min():.6f}, max={norms.max():.6f}")

    def _kmeans_plusplus_init(self, data: torch.Tensor) -> torch.Tensor:
        """K-means++ 初始化（使用余弦距离）"""
        n_samples = data.shape[0]
        centroids = torch.zeros(self.n_clusters, self.n_features)

        idx = torch.randint(n_samples, (1,)).item()
        centroids[0] = data[idx]

        for k in range(1, self.n_clusters):
            centroids_k = F.normalize(centroids[:k], p=2, dim=-1).to(data.device)
            similarities = torch.matmul(data, centroids_k.t())
            max_similarities = similarities.max(dim=1).values
            min_distances = 1.0 - max_similarities

            probs = min_distances / min_distances.sum()
            idx = torch.multinomial(probs, 1).item()
            centroids[k] = data[idx]

            if (k + 1) % 100 == 0:
                logger.info(f"  Initialized {k + 1}/{self.n_clusters} centroids")

        return centroids


def train_contrastive_clustering(
    model: ContrastiveClusteringModule,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler = None,
    n_iterations: int = 1000,
    normalize: bool = True,
    temperature: float = 0.07,
    neg_weight: float = 1.0,
    neg_threshold: float = None,
    project_interval: int = 1,
    reinit_threshold: int = 50,
    annealing_start: int = 0,
    log_dir: Path = None,
):
    """训练对比学习聚类模型"""
    logger.info(f"Training with optimizer: {optimizer.__class__.__name__}")
    if neg_weight >= 1.0:
        logger.info(f"Using Contrastive Loss: Cross Entropy + Temperature={temperature}")
    elif neg_weight > 0:
        logger.info(f"Using Mixed Loss: neg_weight={neg_weight}, Temperature={temperature}")
    else:
        logger.info(f"Using Pure K-means Loss (no negative samples)")

    if neg_threshold is not None:
        logger.info(f"Negative threshold: only push negatives with similarity > {neg_threshold}")
    logger.info(f"Project to sphere every {project_interval} iterations")

    if scheduler is not None:
        logger.info(f"Using LR scheduler: {scheduler.__class__.__name__}")

    last_activated = torch.zeros(model.n_clusters, dtype=torch.long, device=model.centroids.device)

    if annealing_start > 0:
        logger.info(f"Dead center reinitialization: threshold={reinit_threshold} iters, stop at iter {annealing_start}")
    else:
        logger.info(f"Dead center reinitialization: threshold={reinit_threshold} iters, no annealing")

    writer = None
    if log_dir is not None:
        writer = SummaryWriter(log_dir=str(log_dir))
        logger.info(f"TensorBoard logging to: {log_dir}")

    model.train()
    dataloader_iter = iter(dataloader)

    t0 = time.time()
    log_interval = 1
    total_samples = 0

    for iteration in range(n_iterations):
        try:
            batch_emb, _ = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            batch_emb, _ = next(dataloader_iter)

        if normalize:
            batch_emb = batch_emb / batch_emb.norm(p=2, dim=-1, keepdim=True)

        batch_emb = batch_emb.to(model.centroids.device)
        batch_size = batch_emb.shape[0]
        total_samples += batch_size

        optimizer.zero_grad()
        loss, labels = model(batch_emb, temperature=temperature, neg_weight=neg_weight, neg_threshold=neg_threshold)
        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        unique_labels = torch.unique(labels)
        last_activated[unique_labels] = iteration

        if (iteration + 1) % project_interval == 0:
            model._project_to_sphere()

        should_reinit = (annealing_start == 0 or iteration < annealing_start)
        if should_reinit:
            n_reinit = model.reinitialize_dead_centers(
                batch_emb, last_activated, iteration, reinit_threshold
            )
            if n_reinit > 0:
                inactive_mask = (iteration - last_activated) > reinit_threshold
                last_activated[inactive_mask] = iteration

        if annealing_start > 0 and iteration == annealing_start:
            logger.info(f"  >>> Entering annealing phase at iter {annealing_start}, no more reinitialization")

        if (iteration + 1) % log_interval == 0:
            elapsed = time.time() - t0
            iter_per_sec = (iteration + 1) / elapsed

            unique_labels = torch.unique(labels)
            n_active = len(unique_labels)
            n_dead = ((iteration - last_activated) > reinit_threshold).sum().item()

            with torch.no_grad():
                centroid_norms = torch.norm(model.centroids, p=2, dim=-1)
                norm_mean = centroid_norms.mean().item()
                norm_std = centroid_norms.std().item()

            current_lr = optimizer.param_groups[0]['lr']

            logger.info(
                f"  Iter {iteration + 1}/{n_iterations} "
                f"({100*(iteration+1)/n_iterations:.0f}%) | "
                f"loss={loss.item():.6f} | "
                f"active={n_active}/{model.n_clusters} | "
                f"dead={n_dead} (>{reinit_threshold}iters) | "
                f"lr={current_lr:.6f} | "
                f"||c||={norm_mean:.4f}±{norm_std:.4f} | "
                f"speed={iter_per_sec:.1f} iter/s"
            )

            if writer is not None:
                writer.add_scalar('train/loss', loss.item(), iteration + 1)
                writer.add_scalar('train/active_centers', n_active, iteration + 1)
                writer.add_scalar('train/dead_centers', n_dead, iteration + 1)
                writer.add_scalar('train/total_samples', total_samples, iteration + 1)
                writer.add_scalar('train/learning_rate', current_lr, iteration + 1)
                writer.add_scalar('train/centroid_norm_mean', norm_mean, iteration + 1)
                writer.add_scalar('train/centroid_norm_std', norm_std, iteration + 1)

    elapsed = time.time() - t0
    logger.info(f"Training done in {elapsed:.2f}s")
    logger.info(f"Total samples processed: {total_samples:,}")

    model._project_to_sphere()

    if writer is not None:
        writer.close()
        logger.info("TensorBoard writer closed")

    return last_activated


def save_model(centroids, output_dir, last_activated=None, final_iteration=None, reinit_threshold=50):
    """保存聚类中心（过滤掉dead centers）"""
    output_dir.mkdir(parents=True, exist_ok=True)

    if last_activated is not None and final_iteration is not None:
        is_alive = (final_iteration - last_activated) <= reinit_threshold
        alive_mask = is_alive.cpu().numpy()
        n_alive = alive_mask.sum()
        n_dead = len(alive_mask) - n_alive

        logger.info(f"Filtering dead centers: {n_alive} alive, {n_dead} dead")
        centroids = centroids[alive_mask]
        logger.info(f"After filtering: {len(centroids)} centroids saved")
    else:
        logger.info("No dead center filtering (last_activated not provided)")

    centroids_path = output_dir / "centroids.npy"
    np.save(centroids_path, centroids)
    logger.info(f"Saved centroids to {centroids_path}")

    centroid_norms = np.linalg.norm(centroids, axis=1)
    logger.info(f"Centroid norms: mean={centroid_norms.mean():.6f}, "
               f"std={centroid_norms.std():.6f}, "
               f"min={centroid_norms.min():.6f}, "
               f"max={centroid_norms.max():.6f}")

    stats_path = output_dir / "model_info.json"
    stats = {
        'n_clusters': len(centroids),
        'n_features': centroids.shape[1],
        'final_iteration': int(final_iteration) if final_iteration is not None else None,
        'reinit_threshold': reinit_threshold,
    }
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved model info to {stats_path}")
    logger.info(f"Final model: {len(centroids)} clusters, {centroids.shape[1]} dimensions")


def collate_fn(batch):
    """自定义 collate 函数"""
    embeddings = torch.stack([item[0] for item in batch])
    metadata = [item[1] for item in batch]
    return embeddings, metadata


def main():
    parser = argparse.ArgumentParser(description='Contrastive Learning Spherical K-means')
    parser.add_argument('--data-dir', '-d', required=True, help='Directory with part-* files')
    parser.add_argument('--output', '-o', required=True, help='Output directory')
    parser.add_argument('--n-clusters', '-k', type=int, default=100, help='Number of clusters')
    parser.add_argument('--batch-size', '-b', type=int, default=1000, help='Batch size')
    parser.add_argument('--n-iterations', '-t', type=int, default=1000, help='Number of iterations')
    parser.add_argument('--init', choices=['uniform_sphere', 'kmeans++', 'random_data'],
                       default='uniform_sphere', help='Initialization method')
    parser.add_argument('--optimizer', choices=['sgd', 'adam', 'adamw'], default='adam')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--lr-min', type=float, default=1e-5, help='Minimum learning rate for cosine decay')
    parser.add_argument('--momentum', type=float, default=0.0, help='SGD momentum')
    parser.add_argument('--temperature', type=float, default=0.07, help='Temperature for contrastive loss (CLIP default: 0.07)')
    parser.add_argument('--neg-weight', type=float, default=1.0, help='Negative sample weight: 0.0=pure K-means, 1.0=full contrastive (default: 1.0)')
    parser.add_argument('--neg-threshold', type=float, default=None, help='Only push negatives with similarity > threshold (e.g., 0.5). None=no threshold')
    parser.add_argument('--project-interval', type=int, default=1, help='Project to sphere every N iterations')
    parser.add_argument('--reinit-threshold', type=int, default=50, help='Reinit centers inactive for M iterations')
    parser.add_argument('--annealing-start', type=int, default=0, help='Stop reinitialization from iter N (0=never stop, always reinit)')
    parser.add_argument('--tensorboard', action='store_true', help='Enable TensorBoard logging')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU')
    parser.add_argument('--no-normalize', action='store_true', help='Disable L2 normalization')
    parser.add_argument('--num-workers', '-w', type=int, default=8, help='Number of workers')
    parser.add_argument('--max-samples', type=int, default=0, help='Max samples (0=all)')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    device = 'cpu' if args.no_gpu else 'cuda'

    logger.info("=" * 60)
    logger.info("Contrastive Learning Spherical K-means")
    logger.info("=" * 60)
    logger.info(f"Data dir: {data_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"N clusters: {args.n_clusters}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"N iterations: {args.n_iterations}")
    logger.info(f"Init method: {args.init}")
    logger.info(f"Optimizer: {args.optimizer}, LR: {args.lr}")
    logger.info(f"Device: {device}")
    logger.info(f"Temperature: {args.temperature}")
    logger.info(f"Neg weight: {args.neg_weight}")
    logger.info(f"Neg threshold: {args.neg_threshold}")
    logger.info(f"Project interval: {args.project_interval}")
    logger.info(f"Reinit threshold: {args.reinit_threshold} iters")
    if args.annealing_start > 0:
        logger.info(f"Annealing start: iter {args.annealing_start}")

    dataset = EmbeddingDataset(data_dir, max_samples=args.max_samples, shuffle_files=True)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers if args.num_workers > 0 else 0,
        collate_fn=collate_fn,
        pin_memory=True if device == 'cuda' and args.num_workers > 0 else False,
        persistent_workers=True if args.num_workers > 0 else False,
    )

    logger.info("Getting feature dimension...")
    for batch_emb, _ in dataloader:
        n_features = batch_emb.shape[1]
        logger.info(f"Feature dimension: {n_features}")
        break

    logger.info("Creating Contrastive Clustering model...")
    model = ContrastiveClusteringModule(
        n_clusters=args.n_clusters,
        n_features=n_features,
        device=device
    )

    if args.init == 'uniform_sphere':
        model.initialize_centroids(method='uniform_sphere')
    else:
        model.initialize_centroids(dataloader, method=args.init)

    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum
        )
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr
        )
    elif args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.n_iterations,
        eta_min=args.lr_min
    )
    logger.info(f"Using CosineAnnealingLR: lr={args.lr} -> {args.lr_min}")

    log_dir = None
    if args.tensorboard:
        log_dir = output_dir / "tensorboard"
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"TensorBoard logs will be saved to: {log_dir}")

    logger.info("Starting training...")
    last_activated = train_contrastive_clustering(
        model,
        dataloader,
        optimizer,
        scheduler=scheduler,
        n_iterations=args.n_iterations,
        normalize=not args.no_normalize,
        temperature=args.temperature,
        neg_weight=args.neg_weight,
        neg_threshold=args.neg_threshold,
        project_interval=args.project_interval,
        reinit_threshold=args.reinit_threshold,
        annealing_start=args.annealing_start,
        log_dir=log_dir,
    )

    logger.info("Saving model...")
    centroids = model.centroids.detach().cpu().numpy()
    save_model(
        centroids,
        output_dir,
        last_activated=last_activated,
        final_iteration=args.n_iterations - 1,
        reinit_threshold=args.reinit_threshold
    )

    logger.info("=" * 60)
    logger.info("Done!")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
