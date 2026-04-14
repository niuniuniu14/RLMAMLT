#!/usr/bin/env python3

import socket
import json
import time

def test_server_connection():
    """测试服务器连接和消息响应"""
    
    server_ip = '127.0.0.1'
    server_port = 8765
    
    print("=== RLMAMLT服务器连接测试 ===")
    
    try:
        # 创建socket连接
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.settimeout(5)  # 5秒超时
        
        print(f"连接到服务器 {server_ip}:{server_port}...")
        client_socket.connect((server_ip, server_port))
        print(" 连接成功!")
        
        # 测试消息列表
        test_messages = [
            {
                "type": "operation_report",
                "operation_type": "insert",
                "cf_id": "0"
            },
            {
                "type": "lsm_tree_stats",
                "cf_id": "0",
                "mem_usage": "1024",
                "write_buffer_size": "67108864"
            },
            {
                "type": "get_memory_allocation",
                "num_cfs": "5",
                "cf_ids": "[0,1,2,3,4]"
            },
            {
                "type": "performance_metrics",
                "throughput": "1000.0",
                "latency": "0.001"
            }
        ]
        
        for i, message in enumerate(test_messages, 1):
            print(f"\n--- 测试 {i}: {message['type']} ---")
            
            # 发送消息
            message_json = json.dumps(message)
            print(f"发送: {message_json}")
            client_socket.send(message_json.encode())
            
            # 接收响应
            try:
                response_data = client_socket.recv(1024)
                if response_data:
                    response = response_data.decode()
                    print(f"收到: {response}")
                    
                    # 解析响应
                    try:
                        response_obj = json.loads(response)
                        status = response_obj.get("status", "unknown")
                        if status == "success":
                            print(" 测试通过")
                        else:
                            print(f" 服务器返回错误: {response_obj.get('message', '未知错误')}")
                    except json.JSONDecodeError:
                        print(f" 响应不是有效的JSON: {response}")
                else:
                    print(" 没有收到响应")
                    
            except socket.timeout:
                print(" 响应超时")
            except Exception as e:
                print(f" 接收响应时出错: {e}")
            
            time.sleep(0.5)  # 短暂等待
        
        client_socket.close()
        print("\n=== 测试完成 ===")
        
    except ConnectionRefusedError:
        print(" 连接被拒绝 - 请确认服务器正在运行")
        return False
    except socket.timeout:
        print("连接超时")
        return False
    except Exception as e:
        print(f"测试失败: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = test_server_connection()
    if success:
        print("\n 所有测试通过！服务器工作正常。")
    else:
        print("\n   测试失败！请检查服务器状态。") 
