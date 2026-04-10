#!/bin/bash
# 聚类训练 → 全量预测 → 启动可视化
# 支持跳过已完成的步骤，重跑安全
# 用法: bash run_cluster.sh

set -e
cd /root/baidu/personal-code/embedding_cluster

# 加载凭证：优先从 .env 读取，也可提前 export 环境变量
[ -f .env ] && source .env
export BCE_ACCESS_KEY=${BCE_ACCESS_KEY:?请先设置 BCE_ACCESS_KEY（写入 .env 或 export）}
export BCE_SECRET_KEY=${BCE_SECRET_KEY:?请先设置 BCE_SECRET_KEY（写入 .env 或 export）}
export BOS_ENDPOINT=${BOS_ENDPOINT:-http://bj.bcebos.com}

LOG=cluster_pipeline.log
exec > >(tee -a "$LOG") 2>&1

echo "========================================"
echo "$(date) - Pipeline Start"
echo "========================================"

# Step 1: 聚类训练（跳过条件：centroids.npy 已存在）
echo ""
echo "$(date) - [Step 1/3] 聚类训练"
echo "----------------------------------------"
if [ -f ./cluster_output/centroids.npy ]; then
    echo "跳过: ./cluster_output/centroids.npy 已存在"
else
    python cluster_spherical_contrastive.py \
        --data-dir ./data/embeddings/ \
        --output ./cluster_output/ \
        --n-clusters 5000 \
        --batch-size 4096 \
        --n-iterations 10000 \
        --num-workers 16
fi
echo "$(date) - [Step 1/3] 聚类训练完成"

# Step 2: 全量预测（跳过条件：clusters.db 已存在）
echo ""
echo "$(date) - [Step 2/3] 全量预测"
echo "----------------------------------------"
if [ -f ./predictions/clusters.db ]; then
    echo "跳过: ./predictions/clusters.db 已存在"
else
    python predict_cluster.py \
        --data-dir ./data/embeddings/ \
        --centroids ./cluster_output/centroids.npy \
        --output-dir ./predictions/ \
        --num-workers 8
fi
echo "$(date) - [Step 2/3] 全量预测完成"

# Step 3: 启动可视化
echo ""
echo "$(date) - [Step 3/3] 启动可视化服务"
echo "----------------------------------------"
python web_viewer.py \
    --centroids ./cluster_output/centroids.npy \
    --stats ./predictions/cluster_stats.json \
    --database ./predictions/clusters.db \
    --host 0.0.0.0 \
    --port 5000 \
    --generate-thumbnails 0 \
    --disable-siglip
