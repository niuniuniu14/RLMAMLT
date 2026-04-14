import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import copy

# Actor网络，输入状态，输出动作
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        
        self.max_action = max_action
        
    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        a = torch.sigmoid(self.l3(a)) * self.max_action
        return a

# Critic网络，输入状态和动作，输出Q值
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        
        # Q1
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)
        
        # Q2
        self.l4 = nn.Linear(state_dim + action_dim, 256)
        self.l5 = nn.Linear(256, 256)
        self.l6 = nn.Linear(256, 1)
        
    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        
        q2 = F.relu(self.l4(sa))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        
        return q1, q2
    
    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)
        
        return q1

# 经验回放缓冲区
class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))
        self.phase_id = np.zeros((max_size,), dtype=np.int32)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def add(self, state, action, next_state, reward, done, phase_id=0):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        self.phase_id[self.ptr] = int(phase_id)
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.not_done[ind]).to(self.device)
        )

    def get_phase_count(self, phase_id):
        if self.size <= 0:
            return 0
        valid_indices = np.arange(self.size) if self.size < self.max_size else np.arange(self.max_size)
        return int(np.sum(self.phase_id[valid_indices] == int(phase_id)))

    def sample_by_phase(self, batch_size, phase_id):
        """仅从指定阶段的经验中采样；若该阶段样本不足，返回None"""
        if self.size <= 0:
            return None
        valid_indices = np.arange(self.size) if self.size < self.max_size else np.arange(self.max_size)
        phase_indices = valid_indices[self.phase_id[valid_indices] == int(phase_id)]
        if phase_indices.size < batch_size:
            return None
        ind = np.random.choice(phase_indices, size=batch_size, replace=True)
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.not_done[ind]).to(self.device),
        )

    def sample_recent(self, batch_size, recent_window):
        """优先从最近窗口采样，适合阶段切换后的快速适应（当前主流程下为备用路径）"""
        # 备用路径（已停用）：
        # 当前阶段隔离训练统一通过 sample_by_phase() 采样，
        # recent 采样暂不参与训练逻辑，保留接口仅用于后续AB实验回切。
        #
        # recent_count = min(int(recent_window), self.size)
        # if recent_count <= 0:
        #     return self.sample(batch_size)
        # # 环形缓冲区：ptr 指向下一次写入位置，最近样本为 ptr-1, ptr-2 ...
        # recent_indices = np.array(
        #     [(self.ptr - 1 - i) % self.max_size for i in range(recent_count)],
        #     dtype=np.int64,
        # )
        # ind = np.random.choice(recent_indices, size=batch_size, replace=True)
        # return (
        #     torch.FloatTensor(self.state[ind]).to(self.device),
        #     torch.FloatTensor(self.action[ind]).to(self.device),
        #     torch.FloatTensor(self.next_state[ind]).to(self.device),
        #     torch.FloatTensor(self.reward[ind]).to(self.device),
        #     torch.FloatTensor(self.not_done[ind]).to(self.device),
        # )
        _ = recent_window
        return self.sample(batch_size)

    def sample_mixed(self, batch_size, recent_ratio=0.0, recent_window=0):
        """混合采样：recent_ratio 比例来自最近窗口，其余来自全局（当前主流程下为备用路径）"""
        # 备用路径（已停用）：
        # 当前训练主路径始终传 active_phase_id，不会走 mixed/recent 采样。
        # 保留方法签名用于后续需要恢复“近期增强”策略时最小改动回切。
        #
        # if recent_ratio <= 0.0 or recent_window <= 0:
        #     return self.sample(batch_size)
        # recent_count = min(int(recent_window), self.size)
        # if recent_count <= 0:
        #     return self.sample(batch_size)
        # n_recent = int(batch_size * recent_ratio)
        # n_recent = max(0, min(n_recent, batch_size))
        # n_global = batch_size - n_recent
        # recent_indices = np.array(
        #     [(self.ptr - 1 - i) % self.max_size for i in range(recent_count)],
        #     dtype=np.int64,
        # )
        # sampled = []
        # if n_recent > 0:
        #     sampled.append(np.random.choice(recent_indices, size=n_recent, replace=True))
        # if n_global > 0:
        #     sampled.append(np.random.randint(0, self.size, size=n_global))
        # ind = np.concatenate(sampled) if len(sampled) > 1 else sampled[0]
        # np.random.shuffle(ind)
        # return (
        #     torch.FloatTensor(self.state[ind]).to(self.device),
        #     torch.FloatTensor(self.action[ind]).to(self.device),
        #     torch.FloatTensor(self.next_state[ind]).to(self.device),
        #     torch.FloatTensor(self.reward[ind]).to(self.device),
        #     torch.FloatTensor(self.not_done[ind]).to(self.device),
        # )
        _ = (recent_ratio, recent_window)
        return self.sample(batch_size)

# DDPG算法实现
class DDPG:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        discount=0.99,
        tau=0.005,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        
        self.max_action = max_action
        self.discount = discount
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        
        self.total_it = 0
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 创建经验回放缓冲区
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)

    def select_action(self, state, add_noise=True, noise_scale=1.0):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        logits = self.actor(state).cpu().data.numpy().flatten()
        
        if add_noise:
            # 探索噪声采用衰减策略：前期探索，后期收敛
            sigma = max(0.01, self.max_action * 0.08 * np.exp(-self.total_it / 7000.0))
            sigma *= max(0.0, float(noise_scale))
            noise = np.random.normal(0, sigma, size=self.action_dim)
            logits = logits + noise

        # softmax 将actor输出映射为概率分配动作
        scaled = logits
        scaled = scaled - np.max(scaled)  # 数值稳定
        exp_scaled = np.exp(scaled)
        prob = exp_scaled / np.sum(exp_scaled)

        return prob
    
    def train(self, batch_size=16, recent_ratio=0.0, recent_window=0, active_phase_id=None):
        self.total_it += 1
        
        # 如果缓冲区中的样本不足以训练，则跳过
        if self.replay_buffer.size < batch_size:
            return
        
        # 阶段隔离采样：若指定active_phase_id，则只从当前阶段经验池采样
        if active_phase_id is not None:
            sampled = self.replay_buffer.sample_by_phase(batch_size, active_phase_id)
            if sampled is None:
                return
            state, action, next_state, reward, not_done = sampled
        else:
            # 备用路径：仅当未启用active_phase_id时，才走recent/global混采逻辑
            state, action, next_state, reward, not_done = self.replay_buffer.sample_mixed(
                batch_size, recent_ratio=recent_ratio, recent_window=recent_window
            )
        
        # 计算目标Q值
        with torch.no_grad():
            # 选择下一个动作并添加目标策略平滑噪声
            noise = (
                torch.randn_like(action) * self.policy_noise
            ).clamp(-self.noise_clip, self.noise_clip)
            
            # 训练时也使用与推理一致的softmax动作语义，避免“训练动作空间”和“执行动作空间”不一致
            next_logits = (self.actor_target(next_state) + noise).clamp(0, self.max_action)
            next_action = torch.softmax(next_logits, dim=1)
            
            # 计算目标Q值
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.discount * target_Q
        
        # 计算当前Q值
        current_Q1, current_Q2 = self.critic(state, action)
        
        # 计算Critic损失
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        
        # 优化Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 延迟策略更新
        if self.total_it % self.policy_freq == 0:
            # 计算Actor损失
            actor_logits = self.actor(state).clamp(0, self.max_action)
            actor_action = torch.softmax(actor_logits, dim=1)
            actor_loss = -self.critic.Q1(state, actor_action).mean()
            
            # 优化Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            
            # 更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
    def save(self, filename):
        torch.save(self.critic.state_dict(), filename + "_critic")
        torch.save(self.critic_optimizer.state_dict(), filename + "_critic_optimizer") #did not see this
        
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer") #did not see this either
    
    def load(self, filename):
        self.critic.load_state_dict(torch.load(filename + "_critic"))
        self.critic_optimizer.load_state_dict(torch.load(filename + "_critic_optimizer"))
        self.critic_target = copy.deepcopy(self.critic)
        
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        self.actor_target = copy.deepcopy(self.actor)
        
    def add_experience(self, state, action, next_state, reward, done, phase_id=0):
        """
        添加经验到回放缓冲区
        """
        self.replay_buffer.add(state, action, next_state, reward, done, phase_id=phase_id)

# 计算奖励函数
def calculate_reward(throughput, prev_throughput, latency, prev_latency):
    """
    备用奖励函数（已停用）。
    当前训练主流程的奖励由 rlmamlt_embedded.py::calculate_reward_with_memory 计算并写入经验池。
    """
    # 原逻辑保留在注释中，便于后续对比实验时快速恢复：
    # throughput_reward = 0
    # if prev_throughput > 0:
    #     throughput_reward = (throughput - prev_throughput) / prev_throughput
    #
    # latency_reward = 0
    # if prev_latency > 0:
    #     latency_reward = (prev_latency - latency) / prev_latency
    #
    # reward = 0.7 * throughput_reward + 0.3 * latency_reward
    # reward = np.clip(reward, -1, 1)
    # return reward

    _ = (throughput, prev_throughput, latency, prev_latency)
    return 0.0

# 构建状态向量
def build_state_vector(cf_stats_list, total_ops, total_inserts, total_updates): #每棵树的内存，任务的操作数，插入操作数，更新操作数
    """
    根据列族统计信息构建状态向量
    """
    # 计算全局的写入比例  
    global_write_ratio = 0    
    if total_ops > 0:
        global_write_ratio = total_inserts / total_ops
    
    # 构建状态向量：每个列族的操作比例和写入比例，全局写入比例   
    state = []
    
    for cf_stats in cf_stats_list:
        cf_ops = cf_stats['inserts'] + cf_stats['updates']
        cf_ratio = 0
        if total_ops > 0:
            cf_ratio = cf_ops / total_ops  #每棵树的操作数占总操作数的比例
        
        cf_write_ratio = 0
        if cf_ops > 0:
            cf_write_ratio = cf_stats['inserts'] / cf_ops
        
        # 添加此列族的特征
        state.append(cf_ratio)    
        state.append(cf_write_ratio)  
    
    # 添加全局写入比例
    state.append(global_write_ratio)
    
    return np.array(state, dtype=np.float32) 
