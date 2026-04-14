import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from datetime import datetime
import logging

# Actor 网络定义
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.layer_1 = nn.Linear(state_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, action_dim)
        self.max_action = max_action
        
    def forward(self, x):
        x = torch.relu(self.layer_1(x))
        x = torch.relu(self.layer_2(x))
        x = torch.tanh(self.layer_3(x))
        # 输出范围映射到[0, 1]，表示每棵树的内存分配比例
        return (x + 1) / 2 * self.max_action

# Critic 网络定义
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # Q1
        self.layer_1 = nn.Linear(state_dim + action_dim, 400)
        self.layer_2 = nn.Linear(400, 300)
        self.layer_3 = nn.Linear(300, 1)
        # Q2
        self.layer_4 = nn.Linear(state_dim + action_dim, 400)
        self.layer_5 = nn.Linear(400, 300)
        self.layer_6 = nn.Linear(300, 1)
        
    def forward(self, x, u):
        xu = torch.cat([x, u], 1)
        
        # Q1
        x1 = torch.relu(self.layer_1(xu))
        x1 = torch.relu(self.layer_2(x1))
        x1 = self.layer_3(x1)
        
        # Q2
        x2 = torch.relu(self.layer_4(xu))
        x2 = torch.relu(self.layer_5(x2))
        x2 = self.layer_6(x2)
        
        return x1, x2
    
    def Q1(self, x, u):
        xu = torch.cat([x, u], 1)
        
        x1 = torch.relu(self.layer_1(xu))
        x1 = torch.relu(self.layer_2(x1))
        x1 = self.layer_3(x1)
        
        return x1

# 经验回放缓冲区
class ReplayBuffer:
    def __init__(self, max_size=1000000):
        self.storage = deque(maxlen=max_size)
    
    def add(self, transition):
        self.storage.append(transition)
    
    def sample(self, batch_size):
        batch = random.sample(self.storage, batch_size)
        
        # 转换为numpy数组便于处理
        state = np.array([t[0] for t in batch])
        action = np.array([t[1] for t in batch])
        reward = np.array([t[2] for t in batch])
        next_state = np.array([t[3] for t in batch])
        
        return state, action, reward, next_state
    
    def __len__(self):
        return len(self.storage)

# DDPG代理
class DDPGAgent:
    def __init__(self, state_dim, action_dim, max_action, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        self.device = device
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)
        
        self.max_action = max_action
        self.replay_buffer = ReplayBuffer()
        
        self.batch_size = 64
        self.discount = 0.99
        self.tau = 0.005
        self.policy_noise = 0.2
        self.noise_clip = 0.5
        self.policy_freq = 2
        
        self.total_it = 0
    
    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        return self.actor(state).cpu().data.numpy().flatten()
    
    def add_noise_to_action(self, action, noise_scale=0.1):
        """添加探索噪声到动作"""
        action = action + np.random.normal(0, noise_scale, size=action.shape)
        return np.clip(action, 0, 1)  # 确保动作值在[0, 1]范围内
    
    def train(self):
        self.total_it += 1
        
        # 如果缓冲区中的样本不足，则不进行训练
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # 从缓冲区中采样
        state, action, reward, next_state = self.replay_buffer.sample(self.batch_size)
        
        # 转换为PyTorch张量
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward.reshape(-1, 1)).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        
        # 通过目标策略网络获取下一个动作
        next_action = self.actor_target(next_state)
        
        # 添加目标策略平滑化的噪声
        noise = torch.FloatTensor(action.shape).data.normal_(0, self.policy_noise).to(self.device)
        noise = noise.clamp(-self.noise_clip, self.noise_clip)
        next_action = (next_action + noise).clamp(0, self.max_action)
        
        # 获取目标Q值
        target_Q1, target_Q2 = self.critic_target(next_state, next_action)
        target_Q = torch.min(target_Q1, target_Q2)
        target_Q = reward + self.discount * target_Q
        
        # 获取当前Q值
        current_Q1, current_Q2 = self.critic(state, action)
        
        # 计算Critic损失
        critic_loss = nn.MSELoss()(current_Q1, target_Q) + nn.MSELoss()(current_Q2, target_Q)
        
        # 优化Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 延迟策略更新
        if self.total_it % self.policy_freq == 0:
            # 计算Actor损失
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            
            # 优化Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # 软更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, filename):
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.actor.state_dict(), filename + "_actor")
    
    def load(self, filename):
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.critic_target.load_state_dict(torch.load(filename + "_critic"))
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_target.load_state_dict(torch.load(filename + "_actor"))

# 状态收集器
class StateCollector:
    def __init__(self):
#        self.workload_stats = {}  # 工作负载统计
#        self.lsm_tree_stats = {}  # LSM树统计
        self.workload_stats = {0: {'update_ratio': 0.5, 'insert_ratio': 0.5}}  # 工作负载统计
        self.lsm_tree_stats = {str(i): {'mem_usage': 0.0, 'write_buffer_size': 64*1024*1024} 
                              for i in range(10)}  # LSM树统计，初始化10个列族  

    def update_workload_stats(self, task_id, update_ratio, insert_ratio):
        """更新工作负载统计信息"""
        self.workload_stats[task_id] = {
            'update_ratio': update_ratio,
            'insert_ratio': insert_ratio
        }
    
    def update_lsm_tree_stats(self, cf_id, mem_usage, write_buffer_size):
        """更新LSM树内存状态"""
        self.lsm_tree_stats[cf_id] = {
            'mem_usage': mem_usage,
            'write_buffer_size': write_buffer_size
        }
    
    def get_state(self):
        """返回当前状态，用于输入到DDPG模型"""
#        # 构造状态向量
#        state = []
        # 确保状态向量维度固定为10（对应10个列族）
        state = np.zeros(10)
        
#        # 添加工作负载信息
#        for task_id in sorted(self.workload_stats.keys()):
#            state.append(self.workload_stats[task_id]['update_ratio'])
#            state.append(self.workload_stats[task_id]['insert_ratio'])
#        
#        # 添加LSM树内存状态
#        for cf_id in sorted(self.lsm_tree_stats.keys()):
#            state.append(self.lsm_tree_stats[cf_id]['mem_usage'])
#            state.append(self.lsm_tree_stats[cf_id]['write_buffer_size'])
#        
#        return np.array(state)
        # 获取最新的任务ID
        latest_task_id = max(self.workload_stats.keys())
        task_stats = self.workload_stats[latest_task_id]
        
        # 对每个列族，计算其状态值
        for i in range(10):
            cf_id = str(i)
            if cf_id in self.lsm_tree_stats:
                # 将内存使用率标准化到[0,1]范围
                mem_usage = self.lsm_tree_stats[cf_id]['mem_usage']
                write_buffer_size = self.lsm_tree_stats[cf_id]['write_buffer_size']
                state[i] = mem_usage / (write_buffer_size + 1e-6)  # 避免除以0
        
        logging.debug(f"生成状态向量: {state}")
        return state

# 指标收集器
class MetricsCollector:
    def __init__(self):
        self.metrics = {}
    
    def update_metrics(self, task_id, throughput, latency):
        """更新性能指标"""
        self.metrics[task_id] = {
            'throughput': throughput,
            'latency': latency
        }
    
    def calculate_reward(self, task_id, prev_throughput=None, prev_latency=None):
        """计算奖励值
        
        奖励基于吞吐量的提高和延迟的降低
        """
        if task_id not in self.metrics:
            return 0.0
        
        curr_throughput = self.metrics[task_id]['throughput']
        curr_latency = self.metrics[task_id]['latency']
        
        # 如果没有之前的指标，只使用当前指标归一化
        if prev_throughput is None or prev_latency is None:
            # 简单归一化，使吞吐量更高、延迟更低的奖励更高
            return curr_throughput / (1.0 + curr_latency)
        
        # 计算相对于之前性能的改进
        throughput_improvement = (curr_throughput - prev_throughput) / max(1.0, prev_throughput)
        latency_improvement = (prev_latency - curr_latency) / max(1.0, prev_latency)
        
        # 综合奖励 (增加吞吐量权重)
        reward = 0.7 * throughput_improvement + 0.3 * latency_improvement
        
        return reward

# RLMAMLT控制器类
class RLMAMLTController:
    def __init__(self, state_dim, action_dim, max_action=1.0):
        self.state_collector = StateCollector()
        self.metrics_collector = MetricsCollector()
        self.agent = DDPGAgent(state_dim, action_dim, max_action)
        self.prev_state = None
        self.prev_action = None
        self.task_id = 0
        
    def setup_new_task(self, task_id, update_ratio, insert_ratio):
        """设置新任务信息"""
        self.task_id = task_id
        self.state_collector.update_workload_stats(task_id, update_ratio, insert_ratio)
    
    def update_lsm_tree_stats(self, cf_id, mem_usage, write_buffer_size):
        """更新LSM树统计信息"""
        self.state_collector.update_lsm_tree_stats(cf_id, mem_usage, write_buffer_size)
    
    def update_metrics(self, throughput, latency):
#        """更新性能指标"""
#        self.metrics_collector.update_metrics(self.task_id, throughput, latency)
        """更新性能指标
        
        Args:
            throughput: 吞吐量 (ops/s)
            latency: 延迟 (ms)
            
        Returns:
            dict: 包含分配结果的字典
        """
        try:
            self.current_metrics = {
                'throughput': float(throughput),
                'latency': float(latency),
                'timestamp': datetime.now().isoformat()
            }
            
            # 更新指标收集器
            self.metrics_collector.update_metrics(self.task_id, float(throughput), float(latency))
            
            # 计算新的内存分配
            allocations = self.get_memory_allocation(explore=True)
            
            # 计算奖励并训练模型
            self.compute_reward_and_train()
            
            # 返回分配结果
            allocation_dict = {str(i): float(alloc) for i, alloc in enumerate(allocations)}
            
            logging.info(f"控制器更新性能指标: throughput={throughput}, latency={latency}")
            #return True
            logging.info(f"新的内存分配: {allocation_dict}")
            
            return allocation_dict

        except Exception as e:
            logging.error(f"控制器更新性能指标失败: {e}")
            #return False
            raise Exception(f"控制器更新性能指标失败: {e}")
    
    def get_memory_allocation(self, explore=True):
        """获取内存分配策略
        
        Args:
            explore: 是否添加噪声进行探索
            
        Returns:
            内存分配向量，表示每棵LSM树的内存分配比例
        """
        current_state = self.state_collector.get_state()
        action = self.agent.select_action(current_state)
        
        if explore:
            action = self.agent.add_noise_to_action(action)
            
        self.prev_state = current_state
        self.prev_action = action
        
        # 归一化确保总和为1
        if sum(action) > 0:
            action = action / sum(action)
            
        return action
    
    def compute_reward_and_train(self):
        """计算奖励并训练模型"""
        if self.prev_state is None or self.prev_action is None:
            return
        
        # 获取当前状态
        current_state = self.state_collector.get_state()
        
        # 从之前的任务找出最近的指标作为比较基准
        prev_task_id = self.task_id - 1 if self.task_id > 0 else 0
        prev_metrics = self.metrics_collector.metrics.get(prev_task_id, None)
        
        if prev_metrics:
            prev_throughput = prev_metrics['throughput']
            prev_latency = prev_metrics['latency']
        else:
            prev_throughput = None
            prev_latency = None
        
        # 计算奖励
        reward = self.metrics_collector.calculate_reward(
            self.task_id, prev_throughput, prev_latency)
        
        # 添加到经验回放缓冲区
        self.agent.replay_buffer.add((self.prev_state, self.prev_action, reward, current_state))
        
        # 训练模型
        self.agent.train()
    
    def save_model(self, path):
        """保存模型"""
        self.agent.save(path)
    
    def load_model(self, path):
        """加载模型"""
        self.agent.load(path) 
