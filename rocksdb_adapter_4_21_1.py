import os
import time
import socket
import threading
from ddpg_model import RLMAMLTController
import numpy as np
from datetime import datetime
import logging
import json

class RocksDBAdapter:
    def __init__(self, host='127.0.0.1', port=8765):
        self.host = host
        self.port = port
        self.server_socket = None
        self.running = False
        self.performance_metrics = {}  # 存储性能指标
        self.controller = RLMAMLTController()  # 初始化RLMAMLT控制器

    def start(self):
        """启动服务器"""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(5)
            self.running = True
            
            print(f"RocksDB适配器已启动，监听 {self.host}:{self.port}")
            
            while self.running:
                try:
                    conn, addr = self.server_socket.accept()
                    print(f"接受连接: {addr}")
                    self.handle_client(conn, addr)
                except Exception as e:
                    print(f"处理连接时出错: {e}")
                    if conn:
                        conn.close()
                        
        except Exception as e:
            print(f"服务器异常: {e}")
        finally:
            self.stop()

    def stop(self):
        """停止服务器"""
        self.running = False
        if self.server_socket:
            self.server_socket.close()
        print("RocksDB适配器已停止。")

    def handle_client(self, conn, addr):
        """处理客户端连接"""
        try:
            while True:
                data = conn.recv(1024)
                if not data:
                    break
                    
                try:
                    # 打印接收到的原始数据
                    print(f"收到数据: {data.decode()}")
                    
                    message = json.loads(data.decode())
                    print(f"解析后的消息: {message}")
                    
                    if message["type"] == "performance_metrics":
                        # 处理性能指标
                        throughput = float(message["throughput"])
                        latency = float(message["latency"])
                        print(f"处理性能指标: throughput={throughput}, latency={latency}")
                        
                        # 更新性能指标
                        self.performance_metrics = {
                            "throughput": throughput,
                            "latency": latency,
                            "timestamp": datetime.now().isoformat()
                        }
                        
                        # 发送成功响应
                        response = {
                            "status": "success",
                            "message": "性能指标已接收"
                        }
                        conn.send(json.dumps(response).encode())
                        
                    elif message["type"] == "get_memory_allocation":
                        # 处理内存分配请求
                        num_cfs = int(message["num_cfs"])
                        cf_ids = json.loads(message["cf_ids"])
                        print(f"处理内存分配请求: num_cfs={num_cfs}, cf_ids={cf_ids}")
                        
                        # 使用RLMAMLT控制器获取内存分配
                        allocations = self.controller.get_memory_allocation(
                            num_cfs, cf_ids, self.performance_metrics
                        )
                        
                        # 发送成功响应
                        response = {
                            "status": "success",
                            "message": "内存分配请求已接收",
                            "allocations": allocations
                        }
                        conn.send(json.dumps(response).encode())
                        
                except json.JSONDecodeError as e:
                    print(f"JSON解析错误: {e}")
                    response = {
                        "status": "error",
                        "message": f"JSON解析错误: {e}"
                    }
                    conn.send(json.dumps(response).encode())
                    
        except Exception as e:
            print(f"处理消息异常: {e}")
            response = {
                "status": "error",
                "message": str(e)
            }
            conn.send(json.dumps(response).encode())
        finally:
            conn.close()

if __name__ == "__main__":
    adapter = RocksDBAdapter()
    adapter.start()
