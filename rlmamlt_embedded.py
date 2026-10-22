#!/usr/bin/env python3
"""
嵌入式RLMAMLT控制器（支持训练）
直接在C++进程中通过命令行调用，无需socket通信
支持奖励计算和模型训练
"""

import sys
import os
import json
import numpy as np
import time
from pathlib import Path

# 跨平台文件锁支持
try:
    import fcntl
    HAS_FCNTL = True
except ImportError:
    HAS_FCNTL = False

# 添加python目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'python'))

try:
    from python.rlmamlt_model import DDPG, calculate_reward
    DDPG_AVAILABLE = True
except ImportError:
    DDPG_AVAILABLE = False
    print("警告: DDPG模型不可用，使用简单策略", file=sys.stderr)

# 配置常量
# BASE_DIR 支持环境变量覆盖：RLMAMLT_EMBEDDED_BASE_DIR 设了就用它，
# 否则回退默认 ~/.rlmamlt_embedded。用于隔离 rlmamlt_priority_example
# 与纯 rlmamlt_example 的 model/replay_buffer/state 目录。
BASE_DIR = os.environ.get(
    "RLMAMLT_EMBEDDED_BASE_DIR",
    os.path.expanduser("~/.rlmamlt_embedded"),
)
MODEL_DIR = os.path.join(BASE_DIR, "model")
REPLAY_BUFFER_DIR = os.path.join(BASE_DIR, "replay_buffer")
STATE_DIR = os.path.join(BASE_DIR, "state")
LOCK_FILE = os.path.join(BASE_DIR, ".lock")

# 综合奖励权重：提高「内存分配与写操作占比一致」的优先级（原 0.4/0.2/0.4 易让吞吐/延迟噪声掩盖匹配信号）
REWARD_WEIGHTS = {
    "throughput": 0.09,
    "latency": 0.01,
    "memory": 0.90,
}

# 训练配置
TRAINING_CONFIG = {
    "min_experiences": 16,         # 最小经验数（达到后即可开始训练）
    "training_frequency": 1,       # 每N个任务尝试训练一次；1 表示每个任务在满足其它条件时都可训练
    # batch_size 需 <= min_experiences，否则 DDPG.train 在 buffer.size < batch_size 时会跳过
    "batch_size": 16,              # 训练批次大小（与 min_experiences 对齐以便尽早真正执行梯度更新）
    "num_training_batches": 20,    # 每次训练的批次数
}

# 自适应训练配置：用于阶段切换后的快速适应
ADAPT_CONFIG = {
    "switch_boost_tasks": 30,           # 阶段切换后探索增强持续任务数
    "switch_l1_threshold": 0.30,        # 判定阶段切换的L1阈值（两棵树90/10切换时约1.6）
    "noise_scale_normal": 1.0,          # 正常阶段探索噪声倍率
    "noise_scale_after_switch": 2.0,    # 切换后噪声放大倍数（降低以提升探索样本质量）
    "force_done_tasks_after_switch": 30, # 切换后前N个transition强制done=True，与boost窗口对齐
    "max_allocation_step": 0.20,        # 每个task各CF分配比例最大变化步长，防止compaction风暴
}

class FileLock:
    """文件锁，确保并发安全（跨平台支持）"""
    def __init__(self, lockfile):
        self.lockfile = lockfile
        self.fd = None
        # 确保锁文件目录存在
        lock_dir = os.path.dirname(lockfile)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
    
    def __enter__(self):
        self.fd = open(self.lockfile, 'w')
        # 尝试获取锁，最多等待5秒
        if HAS_FCNTL:
            # Linux/Unix平台使用fcntl
            start_time = time.time()
            while time.time() - start_time < 5:
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except (IOError, OSError):
                    time.sleep(0.1)
            raise IOError("无法获取文件锁，超时")
        else:
            # Windows平台：使用简单的文件存在性检查
            # 注意：这不是真正的互斥锁，但在大多数情况下足够
            start_time = time.time()
            while time.time() - start_time < 5:
                try:
                    # 尝试创建锁文件（原子操作）
                    if not os.path.exists(self.lockfile):
                        self.fd.write(str(os.getpid()))
                        self.fd.flush()
                        return self
                    else:
                        # 检查锁文件是否过期（超过10秒）
                        try:
                            mtime = os.path.getmtime(self.lockfile)
                            if time.time() - mtime > 10:
                                # 锁文件过期，删除并重新创建
                                os.remove(self.lockfile)
                                self.fd.write(str(os.getpid()))
                                self.fd.flush()
                                return self
                        except:
                            pass
                    time.sleep(0.1)
                except (IOError, OSError):
                    time.sleep(0.1)
            # Windows上如果无法获取锁，仍然继续（单进程环境）
            return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fd:
            try:
                if HAS_FCNTL:
                    fcntl.flock(self.fd, fcntl.LOCK_UN)
                else:
                    # Windows平台：删除锁文件
                    try:
                        os.remove(self.lockfile)
                    except:
                        pass
            except:
                pass
            self.fd.close()

def ensure_dir(path):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)

def save_json(data, filepath):
    """保存JSON文件"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)

def load_json(filepath, default=None):
    """加载JSON文件"""
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except:
            return default
    return default

def calculate_reward_with_memory(throughput, prev_throughput, latency, prev_latency, 
                                  action, cf_operation_ratios):
    """
    计算综合奖励（包含吞吐量、延迟和内存分配奖励）。
    
    补丁说明（更紧跟写操作占比）：
    - 已移除「熵/多样性」项：该项会偏好均匀(如0.5/0.5)，与按负载分配冲突。
    - 内存子奖励仅由「分配比例 vs 写操作占比」的匹配度构成，并叠加 L1 与 MSE 以加大对偏差的惩罚。
    - 总权重见 REWARD_WEIGHTS：提高 memory 权重，使策略更重视对齐负载。
    """
    # 1. 吞吐量奖励（相对改进）
    throughput_reward = 0.0
    if prev_throughput > 0:
        throughput_reward = (throughput - prev_throughput) / prev_throughput
    elif throughput > 0:
        throughput_reward = 0.01
    
    # 2. 延迟奖励（相对改进）
    latency_reward = 0.0
    if prev_latency > 0:
        latency_reward = (prev_latency - latency) / prev_latency
    elif latency > 0:
        latency_reward = 0.01 if latency < 0.1 else -0.01
    
        # 3. 内存分配奖励：仅对齐写操作占比（无熵项）
    memory_reward = 0.0
    if action and cf_operation_ratios:
        action_array = np.array([action.get(str(i), 0.0) for i in range(len(cf_operation_ratios))],
                                dtype=np.float64)
        operation_array = np.array(cf_operation_ratios, dtype=np.float64)
        
        if np.sum(operation_array) > 0:
            operation_array = operation_array / np.sum(operation_array)
        else:
            operation_array = np.ones_like(operation_array) / len(operation_array)
        
        if np.sum(action_array) > 0:
            action_array = action_array / np.sum(action_array)
        else:
            action_array = np.ones_like(action_array) / len(action_array)
        
        # L1 平均误差（与原先一致）
        err_l1 = np.mean(np.abs(action_array - operation_array))
        # 均方误差：对「偏得远」更敏感，鼓励紧贴占比
        err_mse = np.mean((action_array - operation_array) ** 2)
        # 将 MSE 缩放到与 [0,1] 同量级（两棵树下 err_mse 最大约 1.0）
        match_l1 = 1.0 - err_l1
        match_mse = 1.0 - min(1.0, err_mse * 4.0)
        # 综合匹配度：偏重 L1 可解释性，MSE 增强大偏差惩罚
        # 匹配度在[0,1]，再线性映射到[-1,1]，让差动作得到负奖励。
        match_score = 0.65 * match_l1 + 0.35 * match_mse
        memory_reward = 2.0 * match_score - 1.0
    
    reward = (
        REWARD_WEIGHTS["throughput"] * throughput_reward
        + REWARD_WEIGHTS["latency"] * latency_reward
        + REWARD_WEIGHTS["memory"] * memory_reward
    )
    
    reward = np.clip(reward, -1.0, 1.0)
    
    return float(reward)

class PersistenceManager:
    """持久化管理器"""
    
    def __init__(self, base_dir=BASE_DIR, action_dim=None):
        self.base_dir = base_dir
        # 根据 action_dim (即 num_trees) 创建不同的目录，避免不同配置的模型互相干扰
        if action_dim is not None:
            self.model_dir = os.path.join(base_dir, f"model_{action_dim}")
            self.replay_buffer_dir = os.path.join(base_dir, f"replay_buffer_{action_dim}")
            self.state_dir = os.path.join(base_dir, f"state_{action_dim}")
        else:
            # 兼容旧版本（如果没有指定 action_dim，使用默认目录）
            self.model_dir = os.path.join(base_dir, "model")
            self.replay_buffer_dir = os.path.join(base_dir, "replay_buffer")
            self.state_dir = os.path.join(base_dir, "state")
        
        # 确保目录存在
        ensure_dir(self.model_dir)
        ensure_dir(self.replay_buffer_dir)
        ensure_dir(self.state_dir)
    
    def save_model(self, ddpg, state_dim, action_dim):
        """保存模型"""
        try:
            base_path = os.path.join(self.model_dir, "ddpg")
            ddpg.save(base_path)
            
            # 保存元数据
            metadata = {
                "state_dim": state_dim,
                "action_dim": action_dim,
                "total_iterations": ddpg.total_it
            }
            save_json(metadata, os.path.join(self.model_dir, "metadata.json"))
        except Exception as e:
            print(f"保存模型失败: {e}", file=sys.stderr)
    
    def load_model(self, ddpg, state_dim, action_dim):
        """加载模型"""
        try:
            base_path = os.path.join(self.model_dir, "ddpg")
            metadata_path = os.path.join(self.model_dir, "metadata.json")
            
            # 检查模型文件是否存在
            if os.path.exists(base_path + "_actor") and os.path.exists(base_path + "_critic"):
                # 先加载元数据，检查维度是否匹配
                metadata = load_json(metadata_path, {})
                if metadata:
                    saved_state_dim = metadata.get("state_dim")
                    saved_action_dim = metadata.get("action_dim")
                    
                    # 检查维度是否匹配
                    if saved_state_dim is not None and saved_action_dim is not None:
                        if saved_state_dim != state_dim or saved_action_dim != action_dim:
                            print(f"警告: 模型维度不匹配。保存的模型: state_dim={saved_state_dim}, action_dim={saved_action_dim}。"
                                  f"当前请求: state_dim={state_dim}, action_dim={action_dim}。将创建新模型。", file=sys.stderr)
                            return False
                    
                    # 维度匹配，加载模型
                    ddpg.load(base_path)
                    ddpg.total_it = metadata.get("total_iterations", 0)
                    return True
                else:
                    # 没有元数据，尝试加载（可能是旧版本保存的模型）
                    print("警告: 未找到模型元数据，尝试加载模型（可能维度不匹配）", file=sys.stderr)
                    ddpg.load(base_path)
                    return True
        except Exception as e:
            print(f"加载模型失败: {e}", file=sys.stderr)
        return False
    
    def save_replay_buffer(self, buffer):
        """保存经验回放缓冲区"""
        try:
            filepath = os.path.join(self.replay_buffer_dir, "buffer.npz")
            
            # 保存缓冲区数据
            np.savez_compressed(
                filepath,
                state=buffer.state[:buffer.size],
                action=buffer.action[:buffer.size],
                next_state=buffer.next_state[:buffer.size],
                reward=buffer.reward[:buffer.size],
                not_done=buffer.not_done[:buffer.size],
                phase_id=buffer.phase_id[:buffer.size]
            )
            
            # 保存元数据
            metadata = {
                "ptr": int(buffer.ptr),
                "size": int(buffer.size),
                "max_size": int(buffer.max_size),
                "state_dim": int(buffer.state.shape[1]),
                "action_dim": int(buffer.action.shape[1]),
                "has_phase_id": True
            }
            save_json(metadata, os.path.join(self.replay_buffer_dir, "buffer_metadata.json"))
        except Exception as e:
            print(f"保存经验回放缓冲区失败: {e}", file=sys.stderr)
    
    def load_replay_buffer(self, buffer, state_dim=None, action_dim=None):
        """加载经验回放缓冲区"""
        try:
            filepath = os.path.join(self.replay_buffer_dir, "buffer.npz")
            metadata_path = os.path.join(self.replay_buffer_dir, "buffer_metadata.json")
            
            if not os.path.exists(filepath):
                return False
            
            # 加载元数据
            metadata = load_json(metadata_path, {})
            
            if not metadata:
                return False
            
            # 如果提供了维度参数，检查维度是否匹配
            if state_dim is not None and action_dim is not None:
                saved_state_dim = metadata.get("state_dim")
                saved_action_dim = metadata.get("action_dim")
                
                if saved_state_dim is not None and saved_action_dim is not None:
                    if saved_state_dim != state_dim or saved_action_dim != action_dim:
                        print(f"警告: 经验回放缓冲区维度不匹配。保存的缓冲区: state_dim={saved_state_dim}, action_dim={saved_action_dim}。"
                              f"当前请求: state_dim={state_dim}, action_dim={action_dim}。将创建新缓冲区。", file=sys.stderr)
                        return False
            
            # 加载数据
            data = np.load(filepath)
            
            # 恢复缓冲区
            buffer.ptr = metadata.get("ptr", 0)
            buffer.size = metadata.get("size", 0)
            
            # 恢复数据
            if buffer.size > 0:
                buffer.state[:buffer.size] = data['state']
                buffer.action[:buffer.size] = data['action']
                buffer.next_state[:buffer.size] = data['next_state']
                buffer.reward[:buffer.size] = data['reward']
                buffer.not_done[:buffer.size] = data['not_done']
                # 兼容旧版本buffer（没有phase_id字段）
                if 'phase_id' in data.files:
                    buffer.phase_id[:buffer.size] = data['phase_id']
                else:
                    buffer.phase_id[:buffer.size] = 0
            
            return True
        except Exception as e:
            print(f"加载经验回放缓冲区失败: {e}", file=sys.stderr)
            return False
    
    def save_previous_state(self, state, action, metrics):
        """保存前一个状态"""
        save_json({
            "state": state.tolist() if isinstance(state, np.ndarray) else state,
            "timestamp": time.time()
        }, os.path.join(self.state_dir, "previous_state.json"))
        
        save_json({
            "action": action,
            "timestamp": time.time()
        }, os.path.join(self.state_dir, "previous_action.json"))
        
        save_json({
            "throughput": metrics.get("throughput", 0.0),
            "latency": metrics.get("latency", 0.0),
            "timestamp": time.time()
        }, os.path.join(self.state_dir, "previous_metrics.json"))
    
    def load_previous_state(self):
        """加载前一个状态"""
        state_data = load_json(os.path.join(self.state_dir, "previous_state.json"))
        action_data = load_json(os.path.join(self.state_dir, "previous_action.json"))
        metrics_data = load_json(os.path.join(self.state_dir, "previous_metrics.json"))
        
        prev_state = np.array(state_data["state"], dtype=np.float32) if state_data and "state" in state_data else None
        prev_action = action_data.get("action") if action_data else None
        prev_metrics = metrics_data if metrics_data else None
        
        return prev_state, prev_action, prev_metrics
    
    def save_training_state(self, total_iterations, current_phase_id=0, last_stage_signature=None):
        """保存训练状态"""
        save_json({
            "total_iterations": total_iterations,
            "current_phase_id": int(current_phase_id),
            "last_stage_signature": last_stage_signature,
            "last_training_time": time.time()
        }, os.path.join(self.state_dir, "training_state.json"))
    
    def load_training_state(self):
        """加载训练状态"""
        data = load_json(os.path.join(self.state_dir, "training_state.json"), {})
        return {
            "total_iterations": int(data.get("total_iterations", 0)),
            "current_phase_id": int(data.get("current_phase_id", 0)),
            "last_stage_signature": data.get("last_stage_signature", None),
        }

    def append_learning_metric(self, metric):
        """追加写入学习效果指标（jsonl）"""
        filepath = os.path.join(self.state_dir, "learning_metrics.jsonl")
        ensure_dir(os.path.dirname(filepath))
        with open(filepath, "a") as f:
            f.write(json.dumps(metric, ensure_ascii=False) + "\n")

class EmbeddedController:
    """嵌入式控制器，支持训练"""
    
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cf_count = action_dim
        self.last_throughput = 0.0
        self.last_latency = 0.0
        self.last_latency_p50 = 0.0
        self.last_latency_p95 = 0.0
        self.last_latency_p99 = 0.0
        self.cf_operation_counts = [0] * self.cf_count
        self.cf_insert_counts = [0] * self.cf_count
        self.cf_update_counts = [0] * self.cf_count
        self.total_operations = 0
        self.current_task_id = 0
        self.latest_learning_metrics = {}
        self.last_stage_signature = None
        self.current_phase_id = 0
        self.switch_boost_remaining = 0
        self.switch_done_remaining = 0
        self.tasks_since_switch = 10**9
        self.current_noise_scale_used = 1.0
        self.last_task_switch_detected = False
        self.last_transition_done = False
        self.last_applied_allocations = None  # 渐进过渡：上一次实际应用到DB的分配
        
        # 持久化管理器（根据 action_dim 创建不同的目录）
        self.persistence = PersistenceManager(action_dim=action_dim)
        
        # 初始化DDPG模型
        if DDPG_AVAILABLE:
            try:
                self.ddpg = DDPG(state_dim, action_dim, max_action=1.0, floor_ratio=0.10)
                # 尝试加载已有模型
                self.persistence.load_model(self.ddpg, state_dim, action_dim)
                # 无论模型是否加载成功，都尝试加载经验回放缓冲区，避免跨进程时经验池始终从空开始
                self.persistence.load_replay_buffer(self.ddpg.replay_buffer, state_dim, action_dim)
                # 恢复训练迭代计数，保持噪声衰减与训练步数连续
                training_state = self.persistence.load_training_state()
                self.ddpg.total_it = training_state.get("total_iterations", 0)
                self.current_phase_id = training_state.get("current_phase_id", 0)
                self.last_stage_signature = training_state.get("last_stage_signature", None)
                self.use_ddpg = True
            except Exception as e:
                print(f"警告: DDPG初始化失败: {e}，使用简单策略", file=sys.stderr)
                self.use_ddpg = False
        else:
            self.use_ddpg = False
    
    def update_metrics(self, throughput, latency, cf_operations, cf_inserts, cf_updates, total_ops, task_id=0,
                        latency_p50=0.0, latency_p95=0.0, latency_p99=0.0):
        """更新指标并返回内存分配（支持训练）"""
        # 保存延迟百分位数
        self.last_latency_p50 = latency_p50
        self.last_latency_p95 = latency_p95
        self.last_latency_p99 = latency_p99

        # 保存当前指标
        current_metrics = {
            "throughput": throughput,
            "latency": latency
        }
        
        # 保存当前任务ID
        self.current_task_id = task_id
        
        # 更新内部状态
        self.last_throughput = throughput
        self.last_latency = latency
        self.cf_operation_counts = list(cf_operations[:self.cf_count])
        self.cf_insert_counts = list(cf_inserts[:self.cf_count])
        self.cf_update_counts = list(cf_updates[:self.cf_count])
        self.total_operations = total_ops
        current_cf_operation_ratios = self._get_write_ratios()
        self.last_task_switch_detected = self._maybe_trigger_stage_switch(current_cf_operation_ratios)
        
        # 构建当前状态向量
        current_state = self._build_state_vector()
        
        # 加载前一个状态
        prev_state, prev_action, prev_metrics = self.persistence.load_previous_state()
        
        # 如果有前一个状态，计算奖励并存储经验
        if prev_state is not None and prev_action is not None and prev_metrics is not None:
            # 计算各CF的操作比例（保留两位小数用于reward）
            cf_operation_ratios = [round(v, 2) for v in current_cf_operation_ratios]
            
            # 计算奖励
            reward = calculate_reward_with_memory(
                throughput, prev_metrics.get("throughput", 0.0),
                latency, prev_metrics.get("latency", 0.0),
                prev_action, cf_operation_ratios
            )
            
            # 存储经验
            if self.use_ddpg:
                # 阶段切换后窗口内强制done=True，切断跨regime的bootstrapping传播。
                force_done_active = self.switch_done_remaining > 0
                transition_done = bool(force_done_active)
                self.last_transition_done = transition_done
                self.ddpg.add_experience(prev_state, 
                                       np.array([prev_action.get(str(i), 0.0) for i in range(self.cf_count)]),
                                       current_state, reward, transition_done, phase_id=self.current_phase_id)
                if force_done_active:
                    self.switch_done_remaining -= 1
                
                # 保存经验回放缓冲区
                self.persistence.save_replay_buffer(self.ddpg.replay_buffer)
                
                # 判断是否需要训练（基于任务ID）
                if self._should_train(task_id):
                    self._train_model()
        
        # 获取下一个动作
        if self.use_ddpg:
            try:
                # 获取动作
                self.current_noise_scale_used = self._current_noise_scale()
                action = self.ddpg.select_action(
                    current_state, noise_scale=self.current_noise_scale_used
                )

                # 转换为内存分配（保留两位小数）
                allocations = {}
                total_action = np.sum(action)
                
                if total_action > 0:
                    for i in range(self.cf_count):
                        allocations[str(i)] = round(float(action[i] / total_action), 2)
                else:
                    ratio = round(1.0 / self.cf_count, 2)
                    for i in range(self.cf_count):
                        allocations[str(i)] = ratio
                
                # 渐进过渡限制：避免分配骤变引发compaction风暴
                applied = self._apply_gradual_transition(allocations)

                # 保存实际应用的分配（经验池action-reward因果一致）
                self.persistence.save_previous_state(current_state, applied, current_metrics)
                self._record_learning_metrics(applied, task_id)

                self._decay_switch_boost()
                return applied

            except Exception as e:
                print(f"警告: DDPG预测失败: {e}，使用简单策略", file=sys.stderr)
                allocations = self._simple_allocation()
                applied = self._apply_gradual_transition(allocations)
                self.persistence.save_previous_state(current_state, applied, current_metrics)
                self._record_learning_metrics(applied, task_id)
                self._decay_switch_boost()
                return applied
        else:
            allocations = self._simple_allocation()
            applied = self._apply_gradual_transition(allocations)
            self.persistence.save_previous_state(current_state, applied, current_metrics)
            self._record_learning_metrics(applied, task_id)
            self._decay_switch_boost()
            return applied
    
    def _should_train(self, task_id):
        """判断是否应该训练（基于任务ID）"""
        if not self.use_ddpg:
            return False
        
        buffer = self.ddpg.replay_buffer
        
        # 检查当前阶段经验池是否有足够样本（阶段隔离训练）
        phase_count = buffer.get_phase_count(self.current_phase_id)
        if phase_count < TRAINING_CONFIG["min_experiences"]:
            return False
        
        # 检查训练频率（基于任务ID，每N个任务训练一次）
        # 任务ID从1开始，所以检查 task_id % training_frequency == 0
        if task_id <= 0 or task_id % TRAINING_CONFIG["training_frequency"] != 0:
            return False
        
        return True
    
    def _train_model(self):
        """训练模型"""
        if not self.use_ddpg:
            return
        
        try:
            # 当前阶段采用“逻辑新经验池”隔离训练，不再从旧阶段buffer采样

            # 执行训练
            for _ in range(TRAINING_CONFIG["num_training_batches"]):
                self.ddpg.train(
                    batch_size=TRAINING_CONFIG["batch_size"],
                    recent_ratio=0.0,
                    recent_window=0,
                    active_phase_id=self.current_phase_id,
                )
            
            # 保存模型
            self.persistence.save_model(self.ddpg, self.state_dim, self.action_dim)
            
            # 保存训练状态
            self.persistence.save_training_state(
                self.ddpg.total_it,
                current_phase_id=self.current_phase_id,
                last_stage_signature=list(self.last_stage_signature) if self.last_stage_signature is not None else None,
            )
            
        except Exception as e:
            print(f"训练模型失败: {e}", file=sys.stderr)

    def _maybe_trigger_stage_switch(self, current_ratios):
        """检测阶段切换并触发短时探索增强"""
        if not current_ratios:
            return False
        signature = tuple(round(v, 1) for v in current_ratios)
        switched = False
        if self.last_stage_signature is not None:
            prev = np.array(self.last_stage_signature, dtype=np.float64)
            cur = np.array(signature, dtype=np.float64)
            l1_change = float(np.sum(np.abs(cur - prev)))
            if signature != self.last_stage_signature and l1_change >= ADAPT_CONFIG["switch_l1_threshold"]:
                # 阶段切换：逻辑上开启新的经验池（通过phase_id隔离采样）
                self.current_phase_id += 1
                self.switch_boost_remaining = ADAPT_CONFIG["switch_boost_tasks"]
                self.switch_done_remaining = ADAPT_CONFIG["force_done_tasks_after_switch"]
                self.tasks_since_switch = 0
                if self.use_ddpg:
                    self.ddpg.reset_networks()
                    print(f"[RLMAMLT] 阶段切换：重置 actor/critic 网络 (phase_id={self.current_phase_id})", file=sys.stderr)
                    self.persistence.save_training_state(
                        self.ddpg.total_it,
                        current_phase_id=self.current_phase_id,
                        last_stage_signature=list(signature),
                    )
                switched = True
        self.last_stage_signature = signature
        return switched

    def _current_noise_scale(self):
        """阶段切换后短时放大探索噪声"""
        if self.switch_boost_remaining > 0:
            return ADAPT_CONFIG["noise_scale_after_switch"]
        return ADAPT_CONFIG["noise_scale_normal"]

    def _decay_switch_boost(self):
        """每处理完一个任务衰减一次探索增强窗口，并推进切换后计数"""
        if self.switch_boost_remaining > 0:
            self.switch_boost_remaining -= 1
        if self.tasks_since_switch < 10**9:
            self.tasks_since_switch += 1

    def _apply_gradual_transition(self, allocations):
        """限制每个task的分配变化步长，避免write_buffer骤变引发compaction风暴。
        返回实际应用的分配（应存入经验池和日志）。"""
        if self.last_applied_allocations is None:
            self.last_applied_allocations = dict(allocations)
            return allocations

        max_step = ADAPT_CONFIG["max_allocation_step"]
        applied = {}
        for key in allocations:
            prev = self.last_applied_allocations.get(key, allocations[key])
            curr = allocations[key]
            delta = max(-max_step, min(max_step, curr - prev))
            applied[key] = prev + delta

        # 归一化确保总和为1.0
        total = sum(applied.values())
        if total > 0:
            applied = {k: round(v / total, 2) for k, v in applied.items()}

        self.last_applied_allocations = dict(applied)
        return applied

    def _get_write_ratios(self):
        """获取当前任务各CF写操作占比（归一化）"""
        if self.cf_count <= 0:
            return []
        total_ops = sum(self.cf_operation_counts)
        if total_ops <= 0:
            return [1.0 / self.cf_count] * self.cf_count
        return [self.cf_operation_counts[i] / total_ops for i in range(self.cf_count)]

    def _record_learning_metrics(self, allocations, task_id):
        """记录每任务学习效果：分配与写占比的匹配误差（MAE/MSE）"""
        if not allocations:
            self.latest_learning_metrics = {}
            return

        alloc = np.array([float(allocations.get(str(i), 0.0)) for i in range(self.cf_count)], dtype=np.float64)
        write = np.array(self._get_write_ratios(), dtype=np.float64)

        if np.sum(alloc) > 0:
            alloc = alloc / np.sum(alloc)
        else:
            alloc = np.ones_like(write) / len(write)

        if np.sum(write) > 0:
            write = write / np.sum(write)
        else:
            write = np.ones_like(alloc) / len(alloc)

        mae = float(np.mean(np.abs(alloc - write)))
        mse = float(np.mean((alloc - write) ** 2))

        metric = {
            "task_id": int(task_id),
            "current_phase_id": int(self.current_phase_id),
            "timestamp": time.time(),
            "alignment_mae": round(mae, 6),
            "alignment_mse": round(mse, 6),
            "write_ratios": [round(float(v), 6) for v in write.tolist()],
            "allocations": [round(float(v), 6) for v in alloc.tolist()],
            "throughput": float(self.last_throughput),
            "latency": float(self.last_latency),
            "latency_p50": float(self.last_latency_p50),
            "latency_p95": float(self.last_latency_p95),
            "latency_p99": float(self.last_latency_p99),
            "replay_buffer_size": int(self.ddpg.replay_buffer.size) if self.use_ddpg else 0,
            "phase_buffer_size": int(self.ddpg.replay_buffer.get_phase_count(self.current_phase_id)) if self.use_ddpg else 0,
            "total_training_iterations": int(self.ddpg.total_it) if self.use_ddpg else 0,
            "stage_switch_detected": bool(self.last_task_switch_detected),
            "transition_done": bool(self.last_transition_done),
            "switch_boost_remaining": int(self.switch_boost_remaining),
            "switch_done_remaining": int(self.switch_done_remaining),
            "noise_scale_used": float(self.current_noise_scale_used),
            "guided_mix_used": 0.0,
        }
        self.latest_learning_metrics = metric
        self.persistence.append_learning_metric(metric)
    
    def _build_state_vector(self):
        """构建状态向量"""
        state = []
        
        # 1. 任务的操作数（归一化）
        task_ops = float(self.total_operations) / 1000000.0  # 归一化到百万级别
        state.append(round(task_ops, 2))
        
        # 2. 每棵树上的写操作占比（保留两位小数）
        for i in range(self.cf_count):
            if self.total_operations > 0:
                write_ratio = self.cf_operation_counts[i] / self.total_operations
            else:
                write_ratio = 1.0 / self.cf_count
            state.append(round(write_ratio, 2))
        
        # 3. 每棵树上的内存分配（保留两位小数）
        # 从persistence中获取上一次的内存分配
        _, prev_action, _ = self.persistence.load_previous_state()
        if prev_action:
            for i in range(self.cf_count):
                allocation = prev_action.get(str(i), 1.0 / self.cf_count)
                state.append(round(float(allocation), 2))
        else:
            # 如果没有上一次分配，使用均匀分配
            uniform_allocation = 1.0 / self.cf_count
            for i in range(self.cf_count):
                state.append(round(uniform_allocation, 2))
        
        # 确保状态向量维度正确
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def _simple_allocation(self):
        """简单分配策略：基于操作比例（保留两位小数）"""
        allocations = {}
        
        if self.total_operations > 0:
            # 基于操作比例分配
            total_ops = sum(self.cf_operation_counts)
            if total_ops > 0:
                for i in range(self.cf_count):
                    ratio = self.cf_operation_counts[i] / total_ops
                    allocations[str(i)] = round(ratio, 2)
            else:
                # 均匀分配
                ratio = round(1.0 / self.cf_count, 2)
                for i in range(self.cf_count):
                    allocations[str(i)] = ratio
        else:
            # 均匀分配
            ratio = round(1.0 / self.cf_count, 2)
            for i in range(self.cf_count):
                allocations[str(i)] = ratio
        
        # 归一化确保总和为1（保留两位小数）
        total = sum(allocations.values())
        if total > 0:
            for key in allocations:
                allocations[key] = round(allocations[key] / total, 2)
        else:
            ratio = round(1.0 / self.cf_count, 2)
            for i in range(self.cf_count):
                allocations[str(i)] = ratio
        
        return allocations

# 全局控制器实例
_controller = None

def get_controller(state_dim, action_dim):
    """获取或创建控制器实例"""
    global _controller
    if _controller is None or _controller.state_dim != state_dim or _controller.action_dim != action_dim:
        _controller = EmbeddedController(state_dim, action_dim)
    return _controller

def _normalize_cf_ids(raw_cf_ids, action_dim):
    """规范化CF ID顺序；若输入不合法则回退到[0..action_dim-1]"""
    default_cf_ids = list(range(action_dim))
    if not isinstance(raw_cf_ids, list):
        return default_cf_ids
    try:
        cf_ids = [int(x) for x in raw_cf_ids]
    except Exception:
        return default_cf_ids
    if len(cf_ids) != action_dim:
        return default_cf_ids
    return cf_ids

def _map_request_array_to_dense(arr, cf_ids, action_dim):
    """
    将按cf_ids顺序传入的数组，映射到内部固定维度(按真实cf_id索引)。
    例如 cf_ids=[1,0], arr=[a,b] -> dense[1]=a, dense[0]=b
    """
    dense = [0] * action_dim
    for idx, cf_id in enumerate(cf_ids):
        if idx >= len(arr):
            break
        if 0 <= cf_id < action_dim:
            dense[cf_id] = arr[idx]
    return dense

def _map_dense_allocations_to_cf_ids(allocations, cf_ids, action_dim):
    """
    将内部allocations(按真实cf_id索引)映射回真实CF ID键，避免维度语义错位。
    """
    mapped = {}
    default_ratio = round(1.0 / action_dim, 2) if action_dim > 0 else 0.0
    for pos, cf_id in enumerate(cf_ids):
        val = allocations.get(str(cf_id))
        if val is None:
            # 兼容旧路径：若内部键仍是按位置索引
            val = allocations.get(str(pos), default_ratio)
        mapped[str(cf_id)] = val
    return mapped

def process_request(data):
    """处理单条请求并返回结果字典"""
    state_dim = data.get('state_dim', 10)
    action_dim = data.get('action_dim', 10)
    throughput = data.get('throughput', 0.0)
    latency = data.get('latency', 0.0)
    cf_ids = _normalize_cf_ids(data.get('cf_ids', []), action_dim)
    cf_operations_raw = data.get('cf_operations', [])
    cf_inserts_raw = data.get('cf_inserts', [])
    cf_updates_raw = data.get('cf_updates', [])
    cf_operations = _map_request_array_to_dense(cf_operations_raw, cf_ids, action_dim)
    cf_inserts = _map_request_array_to_dense(cf_inserts_raw, cf_ids, action_dim)
    cf_updates = _map_request_array_to_dense(cf_updates_raw, cf_ids, action_dim)
    total_ops = data.get('total_ops', 0)
    task_id = data.get('task_id', 0)
    latency_p50 = data.get('latency_p50', 0.0)
    latency_p95 = data.get('latency_p95', 0.0)
    latency_p99 = data.get('latency_p99', 0.0)

    controller = get_controller(state_dim, action_dim)
    allocations_dense = controller.update_metrics(
        throughput, latency, cf_operations, cf_inserts, cf_updates, total_ops, task_id,
        latency_p50=latency_p50, latency_p95=latency_p95, latency_p99=latency_p99
    )
    allocations = _map_dense_allocations_to_cf_ids(allocations_dense, cf_ids, action_dim)
    return {
        "status": "success",
        "allocations": allocations,
        "learning_metrics": controller.latest_learning_metrics
    }

def run_worker_mode():
    """常驻worker模式：从stdin读取JSON请求，逐行输出JSON响应"""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            if isinstance(data, dict) and data.get("cmd") == "shutdown":
                try:
                    print(json.dumps({"status": "ok", "message": "shutdown"}), flush=True)
                except BrokenPipeError:
                    pass
                break
            with FileLock(LOCK_FILE):
                result = process_request(data)
            print(json.dumps(result), flush=True)
        except BrokenPipeError:
            break
        except Exception as e:
            try:
                print(json.dumps({"status": "error", "message": str(e)}), flush=True)
            except BrokenPipeError:
                break

def main():
    """主函数：支持单次调用和常驻worker模式"""
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        run_worker_mode()
        return

    if len(sys.argv) < 2:
        print(json.dumps({"status": "error", "message": "缺少参数"}), file=sys.stderr)
        sys.exit(1)

    try:
        # 使用文件锁确保并发安全
        with FileLock(LOCK_FILE):
            # 解析JSON输入
            data = json.loads(sys.argv[1])
            result = process_request(data)
            print(json.dumps(result))
            
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}), file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()

