#!/bin/bash
# run_node1.sh
# 用途：在 2 台虚拟机 × 1 卡环境中，作为从节点启动分布式训练。
# 使用前请把下面的 MASTER_ADDR 改为主节点实际 IP。

set -e

# 请修改为主节点真实 IP
export MASTER_ADDR=${MASTER_ADDR:-"192.168.1.10"}
export NODE_RANK=1
export NNODES=${NNODES:-2}
export NPROC_PER_NODE=${NPROC_PER_NODE:-1}
export MASTER_PORT=${MASTER_PORT:-29500}

echo "启动从节点 (node_rank=1)"
bash run_multimachine.sh
