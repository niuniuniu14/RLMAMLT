#!/usr/bin/env python3
"""
RLMAMLT训练分析脚本
用于分析训练日志和生成可视化图表
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime
import argparse

def parse_training_log(log_file):
    """解析训练日志文件"""
    training_data = {
        'timestamps': [],
        'task_ids': [],
        'cf_operation_ratios': [],
        'actions': [],
        'rewards': [],
        'throughputs': [],
        'latencies': [],
        'states': []
    }
    
    if not os.path.exists(log_file):
        print(f"日志文件不存在: {log_file}")
        return training_data
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
    
    # 跳过头部信息
    start_line = 0
    for i, line in enumerate(lines):
        if line.startswith('[') and '|' in line:
            start_line = i
            break
    
    for line in lines[start_line:]:
        if not line.strip() or not line.startswith('['):
            continue
        
        try:
            # 解析日志行
            parts = line.strip().split(' | ')
            if len(parts) < 7:
                continue
            
            # 提取任务ID
            task_id = int(parts[0].split()[-1])
            
            # 解析CF操作占比
            cf_ratios_str = parts[1].strip('[]')
            cf_ratios = [float(x.split(':')[1]) for x in cf_ratios_str.split(', ')]
            
            # 解析动作
            action_str = parts[2].strip('[]')
            action = [float(x) for x in action_str.split(', ')]
            
            # 解析其他数值
            reward = float(parts[3])
            throughput = float(parts[4])
            latency = float(parts[5])
            
            # 解析状态向量（简化）
            state_str = parts[6].strip('[]').split('...')[0]
            state = [float(x) for x in state_str.split(', ')]
            
            # 添加到数据
            training_data['task_ids'].append(task_id)
            training_data['cf_operation_ratios'].append(cf_ratios)
            training_data['actions'].append(action)
            training_data['rewards'].append(reward)
            training_data['throughputs'].append(throughput)
            training_data['latencies'].append(latency)
            training_data['states'].append(state)
            
        except Exception as e:
            print(f"解析行失败: {line.strip()}, 错误: {e}")
            continue
    
    return training_data

def generate_analysis_plots(training_data, output_dir):
    """生成分析图表"""
    if not training_data['rewards']:
        print("没有训练数据")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建图表
    fig = plt.figure(figsize=(16, 12))
    
    # 子图1: Reward变化
    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(training_data['task_ids'], training_data['rewards'], 'b-', linewidth=2)
    ax1.set_xlabel('任务ID')
    ax1.set_ylabel('奖励值')
    ax1.set_title('奖励变化曲线')
    ax1.grid(True, alpha=0.3)
    
    # 子图2: Throughput变化
    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(training_data['task_ids'], training_data['throughputs'], 'g-', linewidth=2)
    ax2.set_xlabel('任务ID')
    ax2.set_ylabel('吞吐量 (ops/s)')
    ax2.set_title('吞吐量变化曲线')
    ax2.grid(True, alpha=0.3)
    
    # 子图3: Latency变化
    ax3 = plt.subplot(3, 2, 3)
    ax3.plot(training_data['task_ids'], training_data['latencies'], 'r-', linewidth=2)
    ax3.set_xlabel('任务ID')
    ax3.set_ylabel('延迟 (ms)')
    ax3.set_title('延迟变化曲线')
    ax3.grid(True, alpha=0.3)
    
    # 子图4: 奖励分布直方图
    ax4 = plt.subplot(3, 2, 4)
    ax4.hist(training_data['rewards'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    ax4.set_xlabel('奖励值')
    ax4.set_ylabel('频次')
    ax4.set_title('奖励分布')
    ax4.grid(True, alpha=0.3)
    
    # 子图5: CF操作占比热力图（最后几个任务）
    ax5 = plt.subplot(3, 2, 5)
    if len(training_data['cf_operation_ratios']) > 0:
        # 取最后10个任务的数据
        recent_data = training_data['cf_operation_ratios'][-10:]
        cf_data = np.array(recent_data).T  # 转置以便绘制
        
        im = ax5.imshow(cf_data, cmap='YlOrRd', aspect='auto')
        ax5.set_xlabel('任务ID (最近10个)')
        ax5.set_ylabel('CF ID')
        ax5.set_title('CF操作占比热力图')
        plt.colorbar(im, ax=ax5)
        
        # 设置y轴标签
        ax5.set_yticks(range(len(cf_data)))
        ax5.set_yticklabels([f'CF{i}' for i in range(len(cf_data))])
    
    # 子图6: 动作分布热力图（最后几个任务）
    ax6 = plt.subplot(3, 2, 6)
    if len(training_data['actions']) > 0:
        # 取最后10个任务的数据
        recent_actions = training_data['actions'][-10:]
        action_data = np.array(recent_actions).T  # 转置以便绘制
        
        im = ax6.imshow(action_data, cmap='Blues', aspect='auto')
        ax6.set_xlabel('任务ID (最近10个)')
        ax6.set_ylabel('CF ID')
        ax6.set_title('内存分配动作热力图')
        plt.colorbar(im, ax=ax6)
        
        # 设置y轴标签
        ax6.set_yticks(range(len(action_data)))
        ax6.set_yticklabels([f'CF{i}' for i in range(len(action_data))])
    
    plt.tight_layout()
    
    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plot_file = os.path.join(output_dir, f"training_analysis_{timestamp}.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"分析图表已保存: {plot_file}")

def generate_summary_report(training_data, output_dir):
    """生成训练摘要报告"""
    if not training_data['rewards']:
        return
    
    rewards = np.array(training_data['rewards'])
    throughputs = np.array(training_data['throughputs'])
    latencies = np.array(training_data['latencies'])
    
    # 计算统计信息
    summary = f"""
=== RLMAMLT 训练分析报告 ===
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

基本统计:
- 总训练步数: {len(rewards)}
- 训练任务范围: {min(training_data['task_ids'])} - {max(training_data['task_ids'])}

奖励统计:
- 平均奖励: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}
- 最高奖励: {np.max(rewards):.4f}
- 最低奖励: {np.min(rewards):.4f}
- 奖励中位数: {np.median(rewards):.4f}
- 奖励变化趋势: {'上升' if rewards[-1] > rewards[0] else '下降' if rewards[-1] < rewards[0] else '稳定'}

性能统计:
- 平均吞吐量: {np.mean(throughputs):.2f} ± {np.std(throughputs):.2f} ops/s
- 最高吞吐量: {np.max(throughputs):.2f} ops/s
- 最低吞吐量: {np.min(throughputs):.2f} ops/s
- 吞吐量提升: {((np.max(throughputs) - np.min(throughputs)) / np.min(throughputs) * 100):.1f}%

- 平均延迟: {np.mean(latencies):.4f} ± {np.std(latencies):.4f} ms
- 最高延迟: {np.max(latencies):.4f} ms
- 最低延迟: {np.min(latencies):.4f} ms

学习效果分析:
- 奖励稳定性: {'好' if np.std(rewards) < 0.1 else '一般' if np.std(rewards) < 0.2 else '差'}
- 性能提升: {'显著' if np.max(throughputs) > np.mean(throughputs) * 1.5 else '一般' if np.max(throughputs) > np.mean(throughputs) * 1.2 else '不明显'}
- 收敛性: {'已收敛' if abs(rewards[-1] - rewards[-10]) < 0.01 else '未收敛'}

建议:
"""
    
    # 根据数据给出建议
    if np.std(rewards) > 0.2:
        summary += "- 奖励波动较大，建议调整学习率或奖励函数\n"
    
    if np.max(throughputs) < np.mean(throughputs) * 1.2:
        summary += "- 性能提升不明显，建议增加训练步数或调整探索策略\n"
    
    if abs(rewards[-1] - rewards[-10]) > 0.01:
        summary += "- 模型可能未收敛，建议继续训练\n"
    
    summary += "- 建议检查CF操作分布是否合理\n"
    
    # 保存报告
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = os.path.join(output_dir, f"training_report_{timestamp}.txt")
    with open(report_file, 'w') as f:
        f.write(summary)
    
    print(f"训练报告已保存: {report_file}")
    print(summary)

def main():
    parser = argparse.ArgumentParser(description="RLMAMLT训练分析工具")
    parser.add_argument("--log_file", default="/tmp/rocksdb_logs/training_detailed_*.log", 
                       help="训练日志文件路径")
    parser.add_argument("--output_dir", default="/tmp/rocksdb_logs/analysis", 
                       help="输出目录")
    
    args = parser.parse_args()
    
    # 查找最新的日志文件
    import glob
    log_files = glob.glob(args.log_file)
    if not log_files:
        print(f"未找到日志文件: {args.log_file}")
        return
    
    # 使用最新的日志文件
    latest_log = max(log_files, key=os.path.getctime)
    print(f"分析日志文件: {latest_log}")
    
    # 解析训练数据
    training_data = parse_training_log(latest_log)
    
    if not training_data['rewards']:
        print("没有找到有效的训练数据")
        return
    
    # 生成分析图表
    generate_analysis_plots(training_data, args.output_dir)
    
    # 生成摘要报告
    generate_summary_report(training_data, args.output_dir)

if __name__ == "__main__":
    main() 
