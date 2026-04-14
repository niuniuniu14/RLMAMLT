import os
import json
import time
import socket
import threading
from ddpg_model import RLMAMLTController
import numpy as np
from datetime import datetime
import logging

class RocksDBAdapter:
    def __init__(self, ip='127.0.0.1', port=8765, state_dim=10, action_dim=5):
        """初始化RocksDB适配器
        
        Args:
            ip: 监听的IP地址
            port: 监听的端口
            state_dim: 状态向量维度
            action_dim: 动作向量维度
        """
        self.host = ip
        self.port = port
        self.server_socket = None
        self.running = False
        self.performance_metrics = {}
        self.controller = RLMAMLTController(state_dim, action_dim)
        self.lock = threading.Lock()
        self.task_operations = {}
        self.current_task_id = 0
        self.operations_count = 0
        self.task_size = 50000  # 默认每个任务50000个操作
        self.base_time = time.time()
        self.write_counts = {}  # 添加写入频率计数器
        
        # 设置日志目录
        log_dir = os.path.join(os.path.expanduser("~/Softwares/Cursor"), "rocksdb_logs")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"ddpg_learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        
        # 配置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        logging.info("RocksDB适配器初始化完成")
        
    def start_server(self):
        """启动服务器监听来自RocksDB的消息"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)
        self.running = True
        
        print(f"RocksDB适配器已启动，监听 {self.host}:{self.port}")
        
        try:
            while self.running:
                client_socket, addr = self.server_socket.accept()
                print(f"接受连接: {addr}")
                client_thread = threading.Thread(target=self.handle_client, args=(client_socket, addr))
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
    
#    def handle_client(self, client_socket):
#        """处理客户端连接
#        
#        Args:
#            client_socket: 客户端socket
#        """
    def handle_client(self, conn, addr):
        """处理客户端连接"""
        try:
#            while self.running:
#                # 接收消息
#                data = client_socket.recv(4096)
            while True:
                data = conn.recv(1024)
                if not data:
                    break
#                
#                # 解析消息
#                message = data.decode('utf-8')
#                response = self.process_message(message)
#                
#                # 发送响应
#                client_socket.send(response.encode('utf-8'))
                try:
                    message = json.loads(data.decode())
                    logging.debug(f"收到消息: {message}")
                    
                    if message["type"] == "performance_metrics":
                        try:
                            throughput = float(message["throughput"])
                            latency = float(message["latency"])
                            
                            # 更新控制器并获取新的内存分配
                            allocations = self.controller.update_metrics(throughput, latency)
                            
                            response = {
                                "status": "success",
                                "message": "性能指标更新成功",
                                "allocations": allocations
                            }
                            conn.send(json.dumps(response).encode())
                            logging.info(f"成功更新性能指标: throughput={throughput}, latency={latency}")
                            
                        except Exception as e:
                            error_msg = f"处理性能指标时出错: {str(e)}"
                            logging.error(error_msg)
                            response = {
                                "status": "error",
                                "message": error_msg
                            }
                            conn.send(json.dumps(response).encode())
                    
                    elif message["type"] == "operation_report":
                        cf_id = message["cf_id"]
                        operation_type = message["operation_type"]
                        logging.debug(f"收到操作报告: cf_id={cf_id}, operation_type={operation_type}")
                        response = {
                            "status": "success",
                            "message": "操作报告已接收"
                        }
                        conn.send(json.dumps(response).encode())
                        
                except json.JSONDecodeError as e:
                    error_msg = f"JSON解析错误: {str(e)}"
                    logging.error(error_msg)
                    response = {
                        "status": "error",
                        "message": error_msg
                    }
                    conn.send(json.dumps(response).encode())
  
        except Exception as e:
#            print(f"处理客户端异常: {e}")
            error_msg = f"处理客户端连接时出错: {str(e)}"
            logging.error(error_msg)
            try:
                response = {
                    "status": "error",
                    "message": error_msg
                }
                conn.send(json.dumps(response).encode())
            except:
                pass
        finally:
#            client_socket.close()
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
                
#                elif message_type == 'performance_metrics':
#                    # 更新性能指标
#                    throughput = data.get('throughput', 0)
#                    latency = data.get('latency', 0)
#                    
#                    self.controller.update_metrics(throughput, latency)
#                    
#                    return json.dumps({'status': 'success'})

                elif message_type == 'performance_metrics':
                    try:
                        # 更新性能指标
                        throughput = float(data.get('throughput', 0))
                        latency = float(data.get('latency', 0))
                        
                        # 记录性能指标
                        self.performance_metrics = {
                            'throughput': throughput,
                            'latency': latency,
                            'timestamp': datetime.now().isoformat()
                        }
                        
                        # 更新控制器的性能指标
                        self.controller.update_metrics(throughput, latency)
                        
                        logging.info(f"成功更新性能指标: throughput={throughput}, latency={latency}")
                        return json.dumps({
                            'status': 'success',
                            'message': '性能指标更新成功'
                        })
                    except Exception as e:
                        error_msg = f"处理性能指标时出错: {str(e)}"
                        logging.error(error_msg)
                        return json.dumps({
                            'status': 'error',
                            'message': error_msg
                        })
                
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
            self.controller.save_model(path)
    
    def load_model(self, path):
        """加载模型
        
        Args:
            path: 模型加载路径
        """
        with self.lock:
            self.controller.load_model(path)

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
        log_dir = os.path.join(os.path.expanduser("~/Softwares/Cursor"), "rocksdb_logs")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"ddpg_learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        with open(log_file, "a") as f:
            f.write(log_message)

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
        
        # 内存分配奖励（考虑工作负载特征）
        # 1. 计算当前CF的写入频率
        write_freq = np.array([self.write_counts.get(f"tree_{i}", 0) for i in range(1, 11)])
        if np.sum(write_freq) > 0:
            write_freq = write_freq / np.sum(write_freq)  # 归一化
            
            # 2. 计算动作与写入频率的匹配度
            action_match = 1.0 - np.mean(np.abs(action - write_freq))
            
            # 3. 考虑内存分配的均衡性（避免极端分配）
            action_balance = 1.0 - np.std(action)
            
            # 4. 综合内存分配奖励
            memory_reward = 0.7 * action_match + 0.3 * action_balance
        else:
            memory_reward = 1.0 - np.std(action)  # 如果没有写入历史，只考虑均衡性
        
        # 综合奖励
        reward = 0.5 * throughput_reward + 0.3 * (1.0 - latency_penalty) + 0.2 * memory_reward
        
        return reward

if __name__ == "__main__":
#    # 创建并启动RocksDB适配器
#    adapter = RocksDBAdapter(state_dim=10, action_dim=5)
    # 创建并启动RocksDB适配器，状态维度和动作维度都设为10（对应10个列族）
    adapter = RocksDBAdapter(state_dim=10, action_dim=10)
    
    # 启动服务器线程
    server_thread = threading.Thread(target=adapter.start_server)
    server_thread.daemon = True
    server_thread.start()
    
    try:
        # 主线程每小时保存一次模型
        while True:
            time.sleep(3600)
            adapter.save_model("model/rlmamlt_model")
    except KeyboardInterrupt:
        print("正在关闭...")
        adapter.stop_server() 
