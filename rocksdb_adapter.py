import os
import json
import time
import socket
import threading
import sys

# 添加python目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'python'))

try:
    from python.rlmamlt_model import DDPG
    print("成功导入DDPG模型")
except ImportError:
    print("警告: 无法导入DDPG模型，使用简化版本")
    DDPG = None

import numpy as np
from datetime import datetime
import logging
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/tmp/rlmamlt_server.log')
    ]
)

class InferenceRLMAMLTController:
    """推理模式的RLMAMLT控制器，用于生产环境部署"""
    
    def __init__(self, model_path, state_dim=10, action_dim=10):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cf_count = action_dim
        self.model_path = model_path
        
        # 加载预训练模型
        if DDPG is not None:
            try:
                self.ddpg = DDPG(state_dim, action_dim, max_action=1.0)
                self.ddpg.load(model_path)
                self.use_ddpg = True
                print(f"推理模式：已加载模型 {model_path}")
            except Exception as e:
                print(f"推理模式：模型加载失败 {e}")
                self.use_ddpg = False
        else:
            self.use_ddpg = False
            print("推理模式：DDPG不可用，使用简单策略")
    
    def predict_allocation(self, throughput, latency, cf_operation_counts):
        """预测内存分配（推理模式）
        
        Args:
            throughput: 当前吞吐量
            latency: 当前延迟
            cf_operation_counts: 各CF的操作计数
            
        Returns:
            dict: 内存分配建议
        """
        if self.use_ddpg:
            try:
                # 构建状态向量
                state = self._build_state_vector(throughput, latency, cf_operation_counts)
                
                # 获取动作（推理模式不添加噪声）
                action = self.ddpg.select_action(state, add_noise=False)
                
                # 转换为内存分配
                allocations = {}
                total_action = np.sum(action)
                
                if total_action > 0:
                    for i in range(self.cf_count):
                        allocations[str(i)] = float(action[i] / total_action)
                else:
                    ratio = 1.0 / self.cf_count
                    for i in range(self.cf_count):
                        allocations[str(i)] = ratio
                
                return allocations
                
            except Exception as e:
                print(f"推理预测失败: {e}")
                return self._fallback_allocation()
        else:
            return self._fallback_allocation()
    
    def _build_state_vector(self, throughput, latency, cf_operation_counts):
        """构建状态向量"""
        state = np.array([
            throughput / 10000.0,  # 归一化吞吐量
            latency * 1000.0,      # 延迟（毫秒）
            0.5,  # 默认值
            0.5,  # 默认值
            0.5,  # 默认值
            0.2,  # 默认值
            0.2,  # 默认值
            0.2,  # 默认值
            0.2,  # 默认值
            0.2   # 默认值
        ])
        return state
    
    def _fallback_allocation(self):
        """回退分配策略"""
        ratio = 1.0 / self.cf_count
        return {str(i): ratio for i in range(self.cf_count)}
    
    def get_model_info(self):
        """获取模型信息"""
        return {
            "model_path": self.model_path,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "use_ddpg": self.use_ddpg,
            "mode": "inference"
        }


class SimpleRLMAMLTController:
    """简化的RLMAMLT控制器，用于基本的内存分配"""
    
    def __init__(self, state_dim=10, action_dim=10):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cf_count = action_dim
        self.last_throughput = 0
        self.last_latency = 0
        
        # 添加CF操作统计
        self.cf_operation_counts = [0] * self.cf_count
        self.cf_insert_counts = [0] * self.cf_count
        self.cf_update_counts = [0] * self.cf_count
        self.total_operations = 0
        
        # 使用DDPG如果可用，否则使用简单策略
        if DDPG is not None:
            try:
                self.ddpg = DDPG(state_dim, action_dim, max_action=1.0)
                self.use_ddpg = True
                print("使用DDPG控制器")
            except Exception as e:
                print(f"DDPG初始化失败: {e}")
                self.use_ddpg = False
        else:
            self.use_ddpg = False
            print("使用简单控制器")
    
    def update_metrics(self, throughput, latency):
        """更新性能指标并返回内存分配"""
        self.last_throughput = throughput
        self.last_latency = latency
        
        if self.use_ddpg:
            try:
                # 构建反映实际负载的状态向量
                state = self._build_state_vector()
                
                # 获取动作
                action = self.ddpg.select_action(state)
                
                # 转换为内存分配，确保总和为1
                allocations = {}
                total_action = np.sum(action)
                
                if total_action > 0:
                    # 归一化动作值
                    for i in range(self.cf_count):
                        allocations[str(i)] = float(action[i] / total_action)
                else:
                    # 如果动作值全为0，使用均匀分配
                    ratio = 1.0 / self.cf_count
                    for i in range(self.cf_count):
                        allocations[str(i)] = ratio
                
                return allocations
            except Exception as e:
                print(f"DDPG更新失败: {e}")
                # 回退到简单策略
                return self._simple_allocation()
        else:
            return self._simple_allocation()
    
    def _build_state_vector(self):
        """构建反映实际负载的状态向量"""
        state = []
        
        # 全局性能指标
        state.append(self.last_throughput / 10000.0)  # 归一化吞吐量
        state.append(self.last_latency * 1000.0)      # 延迟（毫秒）
        
        # 各CF的操作比例
        for i in range(self.cf_count):
            if self.total_operations > 0:
                cf_ratio = self.cf_operation_counts[i] / self.total_operations
            else:
                cf_ratio = 1.0 / self.cf_count
            state.append(cf_ratio)
        
        # 各CF的插入/更新比例
        for i in range(self.cf_count):
            cf_total = self.cf_insert_counts[i] + self.cf_update_counts[i]
            if cf_total > 0:
                insert_ratio = self.cf_insert_counts[i] / cf_total
            else:
                insert_ratio = 0.5  # 默认值
            state.append(insert_ratio)
        
        # 全局插入/更新比例
        if self.total_operations > 0:
            global_insert_ratio = sum(self.cf_insert_counts) / self.total_operations
        else:
            global_insert_ratio = 0.5
        state.append(global_insert_ratio)
        
        # 确保状态向量维度正确
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def update_cf_operations(self, cf_id, operation_type):
        """更新CF操作统计"""
        if 0 <= cf_id < self.cf_count:
            self.cf_operation_counts[cf_id] += 1
            self.total_operations += 1
            
            if operation_type == "insert":
                self.cf_insert_counts[cf_id] += 1
            elif operation_type == "update":
                self.cf_update_counts[cf_id] += 1
    
    def get_cf_load_info(self):
        """获取CF负载信息"""
        load_info = {}
        for i in range(self.cf_count):
            if self.total_operations > 0:
                operation_ratio = self.cf_operation_counts[i] / self.total_operations
            else:
                operation_ratio = 0.0
            
            cf_total = self.cf_insert_counts[i] + self.cf_update_counts[i]
            if cf_total > 0:
                insert_ratio = self.cf_insert_counts[i] / cf_total
            else:
                insert_ratio = 0.0
            
            load_info[str(i)] = {
                "operation_ratio": operation_ratio,
                "insert_ratio": insert_ratio,
                "total_operations": self.cf_operation_counts[i]
            }
        
        return load_info
    
    def _simple_allocation(self):
        """简单的内存分配策略"""
        # 基于性能动态调整分配
        if self.last_throughput > 5000:
            # 高吞吐量时均匀分配
            ratio = 1.0 / self.cf_count
            return {str(i): ratio for i in range(self.cf_count)}
        else:
            # 低吞吐量时给前几个CF更多内存，但确保总和为1
            allocations = {}
            total_allocated = 0.0
            
            # 给前2个CF分配60%的内存
            for i in range(min(2, self.cf_count)):
                allocations[str(i)] = 0.3
                total_allocated += 0.3
            
            # 剩余40%平均分配给其他CF
            remaining_cfs = self.cf_count - min(2, self.cf_count)
            if remaining_cfs > 0:
                remaining_ratio = (1.0 - total_allocated) / remaining_cfs
                for i in range(2, self.cf_count):
                    allocations[str(i)] = remaining_ratio
            
            # 验证总和为1
            total = sum(allocations.values())
            if abs(total - 1.0) > 0.001:
                # 归一化
                for key in allocations:
                    allocations[key] /= total
            
            return allocations
    
    def update_lsm_tree_stats(self, cf_id, mem_usage, write_buffer_size):
        """更新LSM树统计信息"""
        # 简单记录，不做处理
        pass

    def _calculate_reward(self, throughput, latency, action):
        """计算奖励值
        
        Args:
            throughput: 当前吞吐量 (ops/s)
            latency: 当前延迟 (ms)
            action: 内存分配动作
            
        Returns:
            float: 计算得到的奖励值
        """
        # 基础奖励基于吞吐量（归一化到0-1范围）
        throughput_reward = min(throughput / 20000.0, 1.0)  # 假设最大吞吐量为20000 ops/s
        
        # 延迟奖励（使用sigmoid函数平滑处理）
        latency_penalty = 1.0 / (1.0 + np.exp(-(latency - 50.0) / 10.0))  # 50ms为基准点
        
        # 内存分配奖励（基于负载匹配度）
        memory_reward = 0.0
        
        if self.total_operations > 0:
            # 计算各CF的实际操作比例
            cf_operation_ratios = []
            for i in range(self.cf_count):
                cf_ratio = self.cf_operation_counts[i] / self.total_operations
                cf_operation_ratios.append(cf_ratio)
            
            # 计算动作与操作比例的匹配度
            action_array = np.array([action.get(str(i), 0.0) for i in range(self.cf_count)])
            operation_array = np.array(cf_operation_ratios)
            
            # 匹配度奖励：动作应该与操作比例匹配
            if np.sum(operation_array) > 0:
                # 归一化操作比例
                operation_array = operation_array / np.sum(operation_array)
                
                # 计算匹配度（1 - 平均绝对误差）
                match_error = np.mean(np.abs(action_array - operation_array))
                match_reward = 1.0 - match_error
                
                # 计算负载均衡奖励（避免极端分配，但不强制均匀）
                # 使用熵来衡量分配的多样性
                action_entropy = -np.sum(action_array * np.log(action_array + 1e-8))
                max_entropy = np.log(self.cf_count)
                diversity_reward = action_entropy / max_entropy
                
                # 综合内存分配奖励
                memory_reward = 0.8 * match_reward + 0.2 * diversity_reward
            else:
                # 如果没有操作历史，使用简单的多样性奖励
                action_entropy = -np.sum(action_array * np.log(action_array + 1e-8))
                max_entropy = np.log(self.cf_count)
                memory_reward = action_entropy / max_entropy
        else:
            # 如果没有操作历史，使用简单的多样性奖励
            action_array = np.array([action.get(str(i), 0.0) for i in range(self.cf_count)])
            action_entropy = -np.sum(action_array * np.log(action_array + 1e-8))
            max_entropy = np.log(self.cf_count)
            memory_reward = action_entropy / max_entropy
        
        # 综合奖励（增加内存分配的权重）
        reward = 0.4 * throughput_reward + 0.2 * (1.0 - latency_penalty) + 0.4 * memory_reward
        
        return reward

class RocksDBAdapter:
    def __init__(self, ip='127.0.0.1', port=8765, state_dim=10, action_dim=10):
        """初始化RocksDB适配器
        
        Args:
            ip: 监听的IP地址
            port: 监听的端口
            state_dim: 状态向量维度
            action_dim: 动作向量维度
        """
        self.ip = ip
        self.port = port
        self.controller = SimpleRLMAMLTController(state_dim, action_dim)
        self.lock = threading.Lock()
        self.server_socket = None
        self.running = False
        self.task_operations = {}
        self.current_task_id = 0
        self.operations_count = 0
        self.task_size = 8000000  # 默认每个任务50000个操作
        self.base_time = time.time()
        self.write_counts = {}  # 添加写入频率计数器
        
        # ========== 训练中间信息记录功能 ==========
        self.training_data = {
            'timestamps': [],
            'task_ids': [],
            'cf_operation_ratios': [],  # 每棵树的实际写操作占比
            'actions': [],              # 探索到的动作
            'rewards': [],              # 奖励值
            'throughputs': [],          # 吞吐量
            'latencies': [],            # 延迟
            'states': []                # 状态向量
        }
        self.training_log_file = None
        self.plot_counter = 0
        
        # 初始化训练日志文件
        self._init_training_log()
        
    def _init_training_log(self):
        """初始化训练日志文件"""
        log_dir = "/tmp/rocksdb_logs"
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.training_log_file = os.path.join(log_dir, f"training_detailed_{timestamp}.log")
        
        # 写入日志头
        with open(self.training_log_file, 'w') as f:
            f.write("=== RLMAMLT 训练详细日志 ===\n")
            f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("格式: [时间戳] 任务ID | CF操作占比 | 动作 | 奖励 | 吞吐量 | 延迟 | 状态向量\n")
            f.write("=" * 80 + "\n\n")
    
    def record_training_step(self, task_id, cf_operation_ratios, action, reward, throughput, latency, state):
        """记录训练步骤的详细信息
        
        Args:
            task_id: 任务ID
            cf_operation_ratios: 各CF的操作占比
            action: 探索到的动作
            reward: 奖励值
            throughput: 吞吐量
            latency: 延迟
            state: 状态向量
        """
        # 注释掉训练记录和图表生成以提高性能
        """
        timestamp = time.time()
        
        # 记录到内存
        self.training_data['timestamps'].append(timestamp)
        self.training_data['task_ids'].append(task_id)
        self.training_data['cf_operation_ratios'].append(cf_operation_ratios.copy())
        self.training_data['actions'].append(action.copy())
        self.training_data['rewards'].append(reward)
        self.training_data['throughputs'].append(throughput)
        self.training_data['latencies'].append(latency)
        self.training_data['states'].append(state.copy())
        
        # 写入日志文件
        self._write_training_log_entry(task_id, cf_operation_ratios, action, reward, throughput, latency, state)
        
        # 每10个任务生成一次图表
        if len(self.training_data['task_ids']) % 10 == 0:
            self._generate_training_plots()
        
        # 每100个任务清理一次旧数据（保留最近200个任务的数据）
        if len(self.training_data['task_ids']) % 100 == 0:
            self._cleanup_old_training_data(keep_recent=200)
        """
        pass  # 暂时不记录训练步骤
    
    def _write_training_log_entry(self, task_id, cf_operation_ratios, action, reward, throughput, latency, state):
        """写入训练日志条目"""
        timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 格式化CF操作占比
        cf_ratios_str = "[" + ", ".join([f"CF{i}:{ratio:.3f}" for i, ratio in enumerate(cf_operation_ratios)]) + "]"
        
        # 格式化动作
        action_str = "[" + ", ".join([f"{v:.3f}" for v in action.values()]) + "]"
        
        # 格式化状态向量（只显示前5个值）
        state_str = "[" + ", ".join([f"{v:.3f}" for v in state[:5]]) + "...]"
        
        log_entry = f"[{timestamp_str}] 任务{task_id:3d} | {cf_ratios_str} | {action_str} | {reward:6.4f} | {throughput:8.2f} | {latency:6.4f} | {state_str}\n"
        
        with open(self.training_log_file, 'a') as f:
            f.write(log_entry)
    
    def _generate_training_plots(self, show_recent_only=True, recent_window=100):
        """生成训练过程的可视化图表
        
        Args:
            show_recent_only: 是否只显示最近的数据
            recent_window: 最近数据的窗口大小
        """
        if len(self.training_data['rewards']) < 2:
            return
        
        try:
            # 创建图表
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # 选择要显示的数据范围
            if show_recent_only and len(self.training_data['task_ids']) > recent_window:
                # 只显示最近的数据
                start_idx = len(self.training_data['task_ids']) - recent_window
                task_ids = self.training_data['task_ids'][start_idx:]
                rewards = self.training_data['rewards'][start_idx:]
                throughputs = self.training_data['throughputs'][start_idx:]
                latencies = self.training_data['latencies'][start_idx:]
                title_suffix = f" (最近{recent_window}个任务)"
            else:
                # 显示所有数据
                task_ids = self.training_data['task_ids']
                rewards = self.training_data['rewards']
                throughputs = self.training_data['throughputs']
                latencies = self.training_data['latencies']
                title_suffix = f" (全部{len(task_ids)}个任务)"
            
            # 图1: Reward变化曲线
            ax1.plot(task_ids, rewards, 'b-', linewidth=2, label='Reward')
            ax1.set_xlabel('任务ID')
            ax1.set_ylabel('奖励值')
            ax1.set_title(f'RLMAMLT训练过程 - 奖励变化{title_suffix}')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # 图2: Throughput和Latency变化曲线
            ax2_twin = ax2.twinx()
            
            # 吞吐量曲线（左y轴）
            line1 = ax2.plot(task_ids, throughputs, 'g-', linewidth=2, label='Throughput')
            ax2.set_xlabel('任务ID')
            ax2.set_ylabel('吞吐量 (ops/s)', color='g')
            ax2.tick_params(axis='y', labelcolor='g')
            
            # 延迟曲线（右y轴）
            line2 = ax2_twin.plot(task_ids, latencies, 'r-', linewidth=2, label='Latency')
            ax2_twin.set_ylabel('延迟 (ms)', color='r')
            ax2_twin.tick_params(axis='y', labelcolor='r')
            
            ax2.set_title(f'RLMAMLT训练过程 - 性能指标变化{title_suffix}')
            ax2.grid(True, alpha=0.3)
            
            # 合并图例
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax2.legend(lines, labels, loc='upper left')
            
            plt.tight_layout()
            
            # 保存图表
            log_dir = "/tmp/rocksdb_logs"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_file = os.path.join(log_dir, f"training_plots_{timestamp}.png")
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"训练图表已保存: {plot_file}")
            
        except Exception as e:
            print(f"生成训练图表失败: {e}")
    
    def _cleanup_old_training_data(self, keep_recent=200):
        """清理旧的训练数据，只保留最近的数据
        
        Args:
            keep_recent: 保留最近多少个任务的数据
        """
        if len(self.training_data['task_ids']) <= keep_recent:
            return
        
        print(f"清理旧训练数据，保留最近{keep_recent}个任务的数据...")
        
        # 计算要保留的数据范围
        start_idx = len(self.training_data['task_ids']) - keep_recent
        
        # 清理各个数据列表
        for key in self.training_data:
            if isinstance(self.training_data[key], list):
                self.training_data[key] = self.training_data[key][start_idx:]
        
        print(f"训练数据已清理，当前保留{len(self.training_data['task_ids'])}个任务的数据")
    
    def generate_full_history_plot(self):
        """生成包含所有历史数据的完整图表"""
        if len(self.training_data['rewards']) < 2:
            print("没有足够的训练数据生成完整历史图表")
            return
        
        print("生成完整历史训练图表...")
        self._generate_training_plots(show_recent_only=False)
    
    def update_task_id(self, new_task_id):
        """更新当前任务ID"""
        self.current_task_id = new_task_id
        logging.info(f"更新任务ID为: {new_task_id}")
    
    def get_training_summary(self):
        """获取训练摘要信息"""
        if not self.training_data['rewards']:
            return "暂无训练数据"
        
        rewards = self.training_data['rewards']
        throughputs = self.training_data['throughputs']
        latencies = self.training_data['latencies']
        
        summary = f"""
=== RLMAMLT 训练摘要 ===
总训练步数: {len(rewards)}
平均奖励: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}
最高奖励: {np.max(rewards):.4f}
最低奖励: {np.min(rewards):.4f}

平均吞吐量: {np.mean(throughputs):.2f} ± {np.std(throughputs):.2f} ops/s
最高吞吐量: {np.max(throughputs):.2f} ops/s
最低吞吐量: {np.min(throughputs):.2f} ops/s

平均延迟: {np.mean(latencies):.4f} ± {np.std(latencies):.4f} ms
最高延迟: {np.max(latencies):.4f} ms
最低延迟: {np.min(latencies):.4f} ms

训练日志文件: {self.training_log_file}
"""
        return summary
    
    def start_server(self):
        """启动服务器监听来自RocksDB的消息"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.ip, self.port))
        self.server_socket.listen(5)
        self.running = True
        
        print(f"RocksDB适配器已启动，监听 {self.ip}:{self.port}")
        
        try:
            while self.running:
                conn, addr = self.server_socket.accept()
                print(f"接受连接: {addr}")
                client_thread = threading.Thread(target=self.handle_client, args=(conn, addr))
                client_thread.daemon = True
                client_thread.start()
        except Exception as e:
            print(f"服务器异常: {e}")
        finally:
            self.stop_server()
    
    def stop_server(self):
        """停止服务器"""
        self.running = False
        if self.server_socket:
            self.server_socket.close()
            print("RocksDB适配器已停止")
    
    def handle_client(self, conn, addr):
        """处理客户端连接"""
        try:
            while True:
                data = conn.recv(1024)
                if not data:
                    break
                
                try:
                    message = json.loads(data.decode())
                    logging.info(f"收到消息: {message}")
                    
                    message_type = message.get("type", "")
                    
                    if message_type == "performance_metrics":
                        try:
                            throughput = float(message["throughput"])
                            latency = float(message["latency"])
                            
                            logging.info(f"开始处理性能指标: throughput={throughput}, latency={latency}")
                            
                            # 更新控制器状态但不返回分配建议
                            # 分配建议将在get_memory_allocation消息中返回
                            self.controller.update_metrics(throughput, latency)
                            
                            # 构建简单的成功响应
                            response = {
                                "status": "success"
                            }
                            
                            logging.info(f"准备发送响应: {response}")
                            conn.send(json.dumps(response).encode())
                            logging.info("响应已发送")
                            
                        except Exception as e:
                            error_msg = f"处理性能指标时出错: {str(e)}"
                            logging.error(error_msg)
                            response = {
                                "status": "error",
                                "message": error_msg
                            }
                            conn.send(json.dumps(response).encode())
                    
                    elif message_type == "operation_report":
                        # 处理操作报告
                        cf_id = message.get("cf_id", "0")
                        operation_type = message.get("operation_type", "unknown")
                        logging.info(f"收到操作报告: cf_id={cf_id}, operation_type={operation_type}")
                        
                        # 更新控制器的CF操作统计
                        try:
                            cf_id_int = int(cf_id)
                            self.controller.update_cf_operations(cf_id_int, operation_type)
                        except (ValueError, IndexError) as e:
                            logging.warning(f"无效的CF ID: {cf_id}, 错误: {e}")
                        
                        response = {
                            "status": "success"
                        }
                        conn.send(json.dumps(response).encode())
                        logging.info("操作报告响应已发送")
                    
                    elif message_type == "lsm_tree_stats":
                        # 处理LSM树统计信息
                        cf_id = message.get("cf_id", "0")
                        mem_usage = message.get("mem_usage", "0")
                        write_buffer_size = message.get("write_buffer_size", "0")
                        logging.info(f"收到LSM树统计: cf_id={cf_id}, mem_usage={mem_usage}, write_buffer_size={write_buffer_size}")
                        
                        response = {
                            "status": "success"
                        }
                        conn.send(json.dumps(response).encode())
                        logging.info("LSM树统计响应已发送")
                    
                    elif message_type == "update_task_id":
                        # 处理任务ID更新
                        try:
                            new_task_id = int(message.get("task_id", "0"))
                            self.update_task_id(new_task_id)
                            response = {
                                "status": "success"
                            }
                            conn.send(json.dumps(response).encode())
                            logging.info(f"任务ID更新响应已发送: {new_task_id}")
                        except Exception as e:
                            error_msg = f"处理任务ID更新时出错: {str(e)}"
                            logging.error(error_msg)
                            response = {
                                "status": "error",
                                "message": error_msg
                            }
                            conn.send(json.dumps(response).encode())
                    
                    elif message_type == "get_memory_allocation":
                        # 处理内存分配请求
                        num_cfs = int(message.get("num_cfs", "10"))
                        cf_ids_str = message.get("cf_ids", "[0,1,2,3,4,5,6,7,8,9]")
                        logging.info(f"收到内存分配请求: num_cfs={num_cfs}, cf_ids={cf_ids_str}")
                        
                        try:
                            # 解析CF IDs
                            cf_ids_str = cf_ids_str.strip('[]')
                            cf_ids = [int(x.strip()) for x in cf_ids_str.split(',') if x.strip()]
                            
                            # 获取当前CF操作占比
                            cf_operation_ratios = []
                            for i in range(num_cfs):
                                if self.controller.total_operations > 0:
                                    ratio = self.controller.cf_operation_counts[i] / self.controller.total_operations
                                else:
                                    ratio = 1.0 / num_cfs
                                cf_operation_ratios.append(ratio)
                            
                            # 根据最新的性能指标生成内存分配建议
                            if hasattr(self.controller, 'last_throughput') and hasattr(self.controller, 'last_latency'):
                                # 使用控制器的智能分配策略
                                allocations = self.controller.update_metrics(
                                    self.controller.last_throughput, 
                                    self.controller.last_latency
                                )
                                
                                # 获取CF负载信息用于日志
                                cf_load_info = self.controller.get_cf_load_info()
                                logging.info(f"CF负载信息: {cf_load_info}")
                                
                                # ========== 记录训练步骤 ==========
                                # 计算奖励
                                reward = self.controller._calculate_reward(
                                    self.controller.last_throughput,
                                    self.controller.last_latency,
                                    allocations
                                )
                                
                                # 获取当前状态向量
                                current_state = self.controller._build_state_vector()
                                
                                # 记录训练步骤
                                # 注释掉训练步骤记录以提高性能
                                """
                                self.record_training_step(
                                    task_id=self.current_task_id,
                                    cf_operation_ratios=cf_operation_ratios,
                                    action=allocations,
                                    reward=reward,
                                    throughput=self.controller.last_throughput,
                                    latency=self.controller.last_latency,
                                    state=current_state
                                )
                                """
                                
                                # 将分配结果转换为C++客户端能解析的格式
                                allocations_list = []
                                total_ratio = 0.0
                                
                                for cf_id in cf_ids:
                                    cf_id_str = str(cf_id)
                                    if cf_id_str in allocations:
                                        ratio = allocations[cf_id_str]
                                    else:
                                        ratio = 1.0 / len(cf_ids)  # 默认均匀分配
                                    allocations_list.append(f"{cf_id}:{ratio:.6f}")
                                    total_ratio += ratio
                                
                                # 验证总和为1
                                if abs(total_ratio - 1.0) > 0.001:
                                    logging.warning(f"分配比例总和不为1: {total_ratio}，进行归一化")
                                    # 重新构建分配列表，进行归一化
                                    allocations_list = []
                                    for cf_id in cf_ids:
                                        cf_id_str = str(cf_id)
                                        if cf_id_str in allocations:
                                            ratio = allocations[cf_id_str] / total_ratio
                                        else:
                                            ratio = (1.0 / len(cf_ids)) / total_ratio
                                        allocations_list.append(f"{cf_id}:{ratio:.6f}")
                            else:
                                # 如果没有性能指标，使用简单的均匀分配
                                allocation_ratio = 1.0 / len(cf_ids) if cf_ids else 0.2
                                allocations_list = []
                                for cf_id in cf_ids:
                                    allocations_list.append(f"{cf_id}:{allocation_ratio:.6f}")
                                
                                # 即使没有性能指标，也记录训练步骤（使用默认值）
                                # 注释掉训练步骤记录以提高性能
                                """
                                default_allocations = {str(i): allocation_ratio for i in range(len(cf_ids))}
                                self.record_training_step(
                                    task_id=self.current_task_id,
                                    cf_operation_ratios=cf_operation_ratios,
                                    action=default_allocations,
                                    reward=0.5,  # 默认奖励值
                                    throughput=5000.0,  # 默认吞吐量
                                    latency=0.001,  # 默认延迟
                                    state=np.zeros(self.controller.state_dim, dtype=np.float32)
                                )
                                """
                            
                            allocations_str = "[" + ",".join(allocations_list) + "]"
                            
                            response = {
                                "status": "success",
                                "allocations": allocations_str
                            }
                            
                            logging.info(f"准备发送响应: {response}")
                            conn.send(json.dumps(response).encode())
                            logging.info("响应已发送")
                            
                        except Exception as e:
                            error_msg = f"处理内存分配请求时出错: {str(e)}"
                            logging.error(error_msg)
                            response = {
                                "status": "error",
                                "message": error_msg
                            }
                            conn.send(json.dumps(response).encode())
                    
                    else:
                        # 处理未知消息类型
                        logging.warning(f"未知消息类型: {message_type}")
                        response = {
                            "status": "error",
                            "message": f"未知消息类型: {message_type}"
                        }
                        conn.send(json.dumps(response).encode())
                        logging.info("未知消息类型响应已发送")
                
                except json.JSONDecodeError as e:
                    error_msg = f"JSON解析错误: {str(e)}"
                    logging.error(error_msg)
                    response = {
                        "status": "error",
                        "message": error_msg
                    }
                    conn.send(json.dumps(response).encode())
                    logging.info("已发送JSON解析错误响应")
                
        except Exception as e:
            error_msg = f"处理客户端连接时出错: {str(e)}"
            logging.error(error_msg)
            try:
                response = {
                    "status": "error",
                    "message": error_msg
                }
                conn.send(json.dumps(response).encode())
                logging.info("已发送连接错误响应")
            except:
                logging.error("无法发送错误响应")
        finally:
            conn.close()
    
    def process_message(self, message):
        """处理来自RocksDB的消息
        
        Args:
            message: JSON格式的消息
            
        Returns:
            JSON格式的响应
        """
        try:
            data = json.loads(message)
            message_type = data.get('type')
            
            with self.lock:
                if message_type == 'operation_report':
                    # 记录操作类型
                    op_type = data.get('operation_type')
                    cf_id = data.get('cf_id')
                    
                    self.operations_count += 1
                    
                    # 更新任务操作统计
                    if self.current_task_id not in self.task_operations:
                        self.task_operations[self.current_task_id] = {'update': 0, 'insert': 0, 'cf_ops': {}}
                    
                    if op_type == 'update':
                        self.task_operations[self.current_task_id]['update'] += 1
                    elif op_type == 'insert':
                        self.task_operations[self.current_task_id]['insert'] += 1
                    
                    # 按CF ID记录操作
                    if cf_id not in self.task_operations[self.current_task_id]['cf_ops']:
                        self.task_operations[self.current_task_id]['cf_ops'][cf_id] = 0
                    self.task_operations[self.current_task_id]['cf_ops'][cf_id] += 1
                    
                    # 检查是否需要开始新任务
                    if self.operations_count >= self.task_size:
                        self.operations_count = 0
                        self.current_task_id += 1
                        
                        # 更新状态并计算奖励
                        self._update_controller_state()
                        self.controller.compute_reward_and_train()
                    
                    return json.dumps({'status': 'success'})
                
                elif message_type == 'lsm_tree_stats':
                    # 更新LSM树统计信息
                    cf_id = data.get('cf_id')
                    mem_usage = data.get('mem_usage', 0)
                    write_buffer_size = data.get('write_buffer_size', 0)
                    
                    self.controller.update_lsm_tree_stats(cf_id, mem_usage, write_buffer_size)
                    
                    return json.dumps({'status': 'success'})
                
                elif message_type == 'performance_metrics':
                    # 更新性能指标
                    throughput = data.get('throughput', 0)
                    latency = data.get('latency', 0)
                    
                    self.controller.update_metrics(throughput, latency)
                    
                    return json.dumps({'status': 'success'})
                
                elif message_type == 'get_memory_allocation':
                    # 获取内存分配策略
                    num_cfs = data.get('num_cfs', 0)
                    cf_ids = data.get('cf_ids', [])
                    
                    # 确保控制器有足够的统计信息
                    self._update_controller_state()
                    
                    # 获取内存分配向量
                    allocation = self.controller.get_memory_allocation(explore=True)
                    
                    # 确保有足够的分配比例
                    if len(allocation) < len(cf_ids):
                        allocation = [1.0/len(cf_ids)] * len(cf_ids)
                    
                    # 构建响应
                    response = {
                        'status': 'success',
                        'allocations': {}
                    }
                    
                    for i, cf_id in enumerate(cf_ids):
                        response['allocations'][cf_id] = float(allocation[i])
                    
                    return json.dumps(response)
                
                elif message_type == 'state':
                    # 解析状态信息
                    state = np.array(data['state'])
                    
                    # 获取当前阶段信息
                    current_stage = data.get('current_stage', 0)
                    total_stages = data.get('total_stages', 10)
                    stage_ops = data.get('stage_ops', 200000)  # 每个阶段的操作数
                    
                    # 获取当前阶段的insert/update比例
                    insert_ratio = data.get('insert_ratio', 0.5)
                    update_ratio = data.get('update_ratio', 0.5)
                    
                    # 获取当前吞吐量和延迟
                    throughput = data.get('throughput', 0)
                    latency = data.get('latency', 0)
                    
                    # 使用DDPG选择动作
                    action = self.controller.select_action(state)
                    
                    # 计算奖励
                    reward = self._calculate_reward(throughput, latency, action)
                    
                    # 记录学习过程
                    self._log_learning_process(current_stage, total_stages, state, action, 
                                            reward, throughput, latency, insert_ratio, update_ratio)
                    
                    # 将动作发送回RocksDB
                    response = {
                        'type': 'action',
                        'action': action.tolist()
                    }
                    return json.dumps(response)
                
                elif message_type == 'reward':
                    # 处理奖励信息
                    reward = data['reward']
                    self.controller.replay_buffer.push(
                        self.controller.last_state,
                        self.controller.last_action,
                        reward,
                        np.array(data['next_state'])
                    )
                    self.controller.optimize()
                    return "OK"
                
                else:
                    return json.dumps({'status': 'error', 'message': 'Unknown message type'})
        
        except Exception as e:
            print(f"处理消息异常: {e}")
            return json.dumps({'status': 'error', 'message': str(e)})
    
    def _update_controller_state(self):
        """更新控制器状态"""
        if self.current_task_id in self.task_operations:
            task_data = self.task_operations[self.current_task_id]
            total_ops = task_data['update'] + task_data['insert']
            
            if total_ops > 0:
                update_ratio = task_data['update'] / total_ops
                insert_ratio = task_data['insert'] / total_ops
                
                # 更新控制器的工作负载统计
                self.controller.setup_new_task(self.current_task_id, update_ratio, insert_ratio)
    
    def save_model(self, path):
        """保存模型
        
        Args:
            path: 模型保存路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with self.lock:
            try:
                self.controller.save_model(path)
                print(f"模型已保存到: {path}")
                
                # 记录保存信息
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                save_info = f"[{timestamp}] 模型保存成功: {path}\n"
                
                # 保存到日志文件
                log_dir = "/tmp/rocksdb_logs"
                os.makedirs(log_dir, exist_ok=True)
                with open(os.path.join(log_dir, "model_saves.log"), "a") as f:
                    f.write(save_info)
                    
            except Exception as e:
                print(f"模型保存失败: {e}")
    
    def save_model_with_metadata(self, path, metadata=None):
        """保存模型并包含元数据
        
        Args:
            path: 模型保存路径
            metadata: 元数据字典
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with self.lock:
            try:
                # 保存模型
                self.controller.save_model(path)
                
                # 保存元数据
                if metadata:
                    metadata_path = path + "_metadata.json"
                    with open(metadata_path, 'w') as f:
                        json.dump(metadata, f, indent=2)
                
                print(f"模型和元数据已保存到: {path}")
                
            except Exception as e:
                print(f"模型保存失败: {e}")
    
    def load_model(self, path):
        """加载模型
        
        Args:
            path: 模型加载路径
        """
        with self.lock:
            try:
                self.controller.load_model(path)
                print(f"模型已从 {path} 加载")
                
                # 尝试加载元数据
                metadata_path = path + "_metadata.json"
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    print(f"模型元数据: {metadata}")
                    
            except Exception as e:
                print(f"模型加载失败: {e}")

    def _log_learning_process(self, current_stage, total_stages, state, action, 
                            reward, throughput, latency, insert_ratio, update_ratio):
        """记录DDPG学习过程"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_message = f"""
[{timestamp}] 阶段 {current_stage}/{total_stages}
当前状态:
- 内存使用情况: {state[:10]}
- Insert比例: {insert_ratio:.2f}
- Update比例: {update_ratio:.2f}
- 吞吐量: {throughput:.2f} ops/s
- 延迟: {latency:.2f} ms

选择的动作:
- 内存分配: {action}

奖励: {reward:.4f}
"""
        print(log_message)
        
        # 保存到日志文件
        log_dir = "/tmp/rocksdb_logs"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"ddpg_learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        with open(log_file, "a") as f:
            f.write(log_message)

    def _setup_logging(self):
        """设置日志"""
        # 创建日志目录
        log_dir = "/tmp/rocksdb_logs"
        os.makedirs(log_dir, exist_ok=True)
        
        # 创建日志文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"ddpg_learning_{timestamp}.log")
        
        # 配置日志
        self.logger = logging.getLogger("RLMAMLT")
        self.logger.setLevel(logging.INFO)
        
        # 文件处理器
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)

if __name__ == "__main__":
    # 创建并启动RocksDB适配器
    adapter = RocksDBAdapter(state_dim=10, action_dim=10)  # 修改为10个CF
    
    # 启动服务器线程
    server_thread = threading.Thread(target=adapter.start_server)
    server_thread.daemon = True
    server_thread.start()
    
    # 模型保存相关变量
    last_save_time = time.time()
    save_interval = 1800  # 30分钟保存一次
    performance_history = []
    
    try:
        print("RLMAMLT服务器已启动，开始监控...")
        print("模型保存间隔: 30分钟")
        print("模型保存位置: model/rlmamlt_model")
        
        # 主线程定期保存模型
        while True:
            time.sleep(60)  # 每分钟检查一次
            
            current_time = time.time()
            
            # 定期保存模型
            if current_time - last_save_time >= save_interval:
                # 收集性能元数据
                metadata = {
                    "save_time": datetime.now().isoformat(),
                    "total_operations": getattr(adapter, 'total_operations', 0),
                    "current_task_id": getattr(adapter, 'current_task_id', 0),
                    "performance_history": performance_history[-100:],  # 最近100个性能点
                    "model_version": "1.0",
                    "training_duration": current_time - time.time()
                }
                
                # 保存模型和元数据
                adapter.save_model_with_metadata("model/rlmamlt_model", metadata)
                last_save_time = current_time
                
                print(f"定期模型保存完成，时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 性能监控（可选）
            if hasattr(adapter, 'last_throughput') and hasattr(adapter, 'last_latency'):
                performance_point = {
                    "timestamp": current_time,
                    "throughput": adapter.last_throughput,
                    "latency": adapter.last_latency
                }
                performance_history.append(performance_point)
                
                # 保持历史记录在合理范围内
                if len(performance_history) > 1000:
                    performance_history = performance_history[-500:]
                    
    except KeyboardInterrupt:
        print("正在关闭...")
        
        # 输出训练摘要
        # 注释掉训练摘要输出以提高性能
        # print(adapter.get_training_summary())
        
        # 生成最终训练图表
        # 注释掉图表生成以提高性能
        """
        if len(adapter.training_data['rewards']) > 0:
            print("生成最终训练图表...")
            # 生成完整历史图表
            adapter.generate_full_history_plot()
            # 生成最近数据图表
            adapter._generate_training_plots(show_recent_only=True, recent_window=100)
        """
        
        # 保存最终模型
        final_metadata = {
            "save_time": datetime.now().isoformat(),
            "total_operations": getattr(adapter, 'total_operations', 0),
            "current_task_id": getattr(adapter, 'current_task_id', 0),
            "performance_history": performance_history[-100:],
            "model_version": "1.0",
            "training_duration": time.time() - time.time(),
            "final_save": True,
            "training_summary": adapter.get_training_summary()
        }
        
        adapter.save_model_with_metadata("model/rlmamlt_model_final", final_metadata)
        adapter.stop_server() 
