# RLMAMLT：基于强化学习的多LSM树内存分配系统

## 概述

RLMAMLT (Reinforcement Learning-based Memory Allocation for Multi-LSM-Trees) 是一个基于强化学习的系统，用于在多LSM树环境中动态分配内存资源，以提高写入性能。系统根据工作负载的变化和各LSM树的读写模式，自动调整每个LSM树的内存分配比例。

## 系统组件

RLMAMLT 系统由以下组件组成：

1. **DDPG模型**：基于PyTorch实现的深度确定性策略梯度算法，负责学习和预测最优的内存分配策略。
2. **RocksDB适配器**：Python服务，接收来自RocksDB的统计信息，与DDPG模型交互，并返回内存分配建议。
3. **RocksDB集成模块**：对RocksDB进行的修改，用于收集统计信息并应用内存分配策略。

## 编译与运行

### 依赖项

- Python 3.6+
- PyTorch 1.7+
- numpy
- RocksDB（已修改版本）

### 安装Python依赖 

```bash
pip install torch numpy
```

### 编译RocksDB

```bash
git clone https://github.com/facebook/rocksdb.git
cd rocksdb
# 拷贝RLMAMLT相关文件到正确的位置
make -j$(nproc)
```

### 运行RLMAMLT服务器

```bash
# 启动RLMAMLT服务器
python rocksdb_adapter.py
```

### 运行示例程序

```bash
# 在另一个终端中运行示例程序
./examples/rlmamlt_example --db_path /tmp/rocksdb_rlmamlt --server_ip 127.0.0.1 --server_port 8765 --num_trees 5 --total_ops 10000000 --task_size 50000
```

## 系统工作流程

1. RLMAMLT系统会为每个Column Family收集操作统计信息（如insert和update比例）。
2. 每完成一个任务（默认50000个操作），系统会根据当前状态向DDPG模型请求内存分配建议。
3. DDPG模型基于当前工作负载特征和每棵LSM树的操作比例，生成内存分配向量。
4. RocksDB适配器将分配建议应用到各个Column Family，调整其内存参数。
5. DDPG模型会根据调整后的性能指标（吞吐量和延迟）计算奖励并不断学习改进分配策略。

## 参数说明

### DDPG模型参数

- `state_dim`：状态向量维度，决定了可以表示的工作负载特征数量
- `action_dim`：动作向量维度，等于LSM树的数量
- `max_action`：动作的最大值，通常设为1.0（表示100%的内存分配）

### RocksDB适配器参数

- `ip`：服务器IP地址，默认为127.0.0.1
- `port`：服务器端口，默认为8765
- `task_size`：每个任务包含的操作数，默认为50000

### 示例程序参数

- `--db_path`：RocksDB数据库路径
- `--server_ip`：RLMAMLT服务器IP地址
- `--server_port`：RLMAMLT服务器端口
- `--num_trees`：LSM树（Column Family）的数量
- `--total_ops`：总操作数
- `--task_size`：每个任务包含的操作数

## 自定义工作负载

您可以修改 `workload_generator.py` 文件来创建自定义工作负载，包括：

- 修改不同阶段的操作分布（如更多地集中在特定的LSM树上）
- 调整update和insert的比例
- 更改操作的大小和复杂度 