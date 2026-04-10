#!/bin/bash
# BOS PT Embeddings → JSONL 全量转换
# 支持断点续传，中断后重新运行即可

# 加载凭证：优先从 .env 读取，也可提前 export 环境变量
[ -f .env ] && source .env
export BCE_ACCESS_KEY=${BCE_ACCESS_KEY:?请先设置 BCE_ACCESS_KEY（写入 .env 或 export）}
export BCE_SECRET_KEY=${BCE_SECRET_KEY:?请先设置 BCE_SECRET_KEY（写入 .env 或 export）}
export BOS_ENDPOINT=${BOS_ENDPOINT:-http://bj.bcebos.com}

cd /root/baidu/personal-code/embedding_cluster

nohup python prepare_embeddings.py \
    --afs-dir /root/afs_ro/xh-bj-liuli.afs.baidu.com/user/ernie/lakehouse_output/EB5.0-2025-10-02/1363/801001002500000_2/ \
    --bos-prefix dujingdong/data/embeddings/EB5.0-2025-10-02/1363/801001002500000_2/ \
    --bos-bucket bj-copy-secret \
    --output-dir ./data/embeddings/ \
    --num-workers 32 \
    --threads-per-worker 128 \
    --batch-size 1000 \
    > prepare_embeddings.log 2>&1 &

echo "PID: $!"
echo "日志: tail -f prepare_embeddings.log"
echo "进度: ls ./data/embeddings/part-* 2>/dev/null | wc -l"
