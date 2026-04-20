#pragma once

#include <atomic>
#include <cstdio>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rocksdb/db.h"

namespace ROCKSDB_NAMESPACE {

// 任务完成数据：主线程提交给后台分配线程，用于训练和应用内存分配（低延迟通信）
struct TaskCompletionData {
  double throughput = 0.0;
  double latency_ms = 0.0;
  double latency_p50_ms = 0.0;
  double latency_p95_ms = 0.0;
  double latency_p99_ms = 0.0;
  uint64_t total_ops = 0;
  uint32_t task_id = 0;
  std::unordered_map<uint32_t, uint64_t> cf_operations;
  std::unordered_map<uint32_t, uint64_t> cf_inserts;
  std::unordered_map<uint32_t, uint64_t> cf_updates;
};

// RLMAMLT - Reinforcement Learning-based Memory Allocation of Multi-LSM-Trees
// 用于在多LSM树环境中基于强化学习动态调整内存分配

class RLMAMLTClient {
 public:
  // 构造函数
  RLMAMLTClient(const std::string& server_ip = "127.0.0.1", int server_port = 8765);
  
  // 析构函数
  ~RLMAMLTClient();
  
  // 禁止拷贝
  RLMAMLTClient(const RLMAMLTClient&) = delete;
  RLMAMLTClient& operator=(const RLMAMLTClient&) = delete;
  
  // 连接到RLMAMLT服务器
  Status Connect();
  
  // 关闭连接
  void Close();
  
  // 获取连接状态
  bool IsConnected() const { return connected_; }
  
  // 报告操作类型
  Status ReportOperation(const std::string& operation_type, uint32_t cf_id);
  
  // 报告LSM树统计信息
  Status ReportTreeStats(uint32_t cf_id, size_t mem_usage, size_t write_buffer_size);
  
  // 报告性能指标
  Status ReportPerformanceMetrics(double throughput, double latency);
  
  // 更新任务ID
  Status UpdateTaskId(uint32_t task_id);
  
  // 获取内存分配策略
  Status GetMemoryAllocation(
      const std::vector<uint32_t>& cf_ids,
      std::unordered_map<uint32_t, double>* allocations);
  
 private:
  // 发送请求并接收响应
  Status SendRequest(const std::string& request, std::string* response);
  
  std::string server_ip_;
  int server_port_;
  int socket_fd_;
  std::mutex mutex_;
  std::atomic<bool> connected_;
};

// RLMAMLT管理器，管理与Python模型的通信和内存分配策略
class RLMAMLTManager {
 public:
  // 单例模式
  static RLMAMLTManager* GetInstance();
  
  // 初始化（socket模式）
  Status Initialize(const std::string& server_ip = "127.0.0.1", int server_port = 8765);
  
  // 初始化（嵌入Python模式，无需socket通信）
  Status InitializeEmbedded(int state_dim = 10, int action_dim = 10);
  
  // 注册Column Family
  void RegisterColumnFamily(uint32_t cf_id, ColumnFamilyHandle* cf_handle);
  
  // 取消注册Column Family
  void UnregisterColumnFamily(uint32_t cf_id);
  
  // 报告操作
  void ReportOperation(const std::string& operation_type, uint32_t cf_id);
  
  // 报告延迟（用于嵌入模式）
  void ReportLatency(double latency_ms);
  
  // 更新内存分配策略
  Status UpdateMemoryAllocation(DB* db);
  
  // 获取Column Family当前写操作比例
  double GetColumnFamilyWriteRatio(uint32_t cf_id) const;
  
  // 启动/停止性能监控线程
  void StartPerformanceMonitoring(DB* db);
  void StopPerformanceMonitoring();
  
  // 通知任务完成
  void NotifyTaskComplete();
  
  // 更新任务ID
  Status UpdateTaskId(uint32_t task_id);
  
  // 嵌入模式：启动后台分配线程（与主线程并行执行模型训练和应用内存分配）
  // 主线程仅做数据库写入，任务结束后通过 SubmitTaskCompletionData 提交数据，不阻塞
  void StartBackgroundAllocationWorker(DB* db);
  void StopBackgroundAllocationWorker();
  void SubmitTaskCompletionData(double throughput, double latency_ms,
                                double latency_p50_ms = 0.0,
                                double latency_p95_ms = 0.0,
                                double latency_p99_ms = 0.0);
  // 嵌入模式+后台分配：将主线程每个任务的数据写入起止时间写入管理器日志（与副线程训练日志对照）
  void LogEmbeddedMainThreadWriteStart(uint32_t task_id);
  void LogEmbeddedMainThreadWriteEnd(uint32_t task_id, double write_elapsed_sec);
  
  // 析构函数
  ~RLMAMLTManager();
  
 private:
  // 私有构造函数（单例模式）
  RLMAMLTManager();
  
  // 性能监控线程函数
  void PerformanceMonitoringThread(DB* db);
  
  // 更新性能指标
  void UpdatePerformanceMetrics(DB* db);
  
  // 嵌入模式的辅助方法
  Status GetEmbeddedAllocation(const std::vector<uint32_t>& cf_ids,
                               std::unordered_map<uint32_t, double>* allocations);
  Status GetEmbeddedAllocationWithData(const std::vector<uint32_t>& cf_ids,
                                      const TaskCompletionData& data,
                                      std::unordered_map<uint32_t, double>* allocations);
  Status ApplyAllocationsToDB(DB* db,
                             const std::unordered_map<uint32_t, double>& allocations,
                             bool log_apply_details = false);
  void LogEmbeddedAllocationDetails(uint32_t task_id,
                                   const std::unordered_map<uint32_t, double>& allocations);
  Status StartEmbeddedPythonWorker();
  void StopEmbeddedPythonWorker();
  Status SendEmbeddedWorkerRequest(const std::string& json_data, std::string* response);
  Status ParseAllocationsFromResponse(const std::string& response,
                                      std::unordered_map<uint32_t, double>* allocations);
  void BackgroundAllocationWorkerThread(DB* db);
  
  // 成员变量
  std::unique_ptr<RLMAMLTClient> client_;
  bool use_embedded_mode_;
  int embedded_state_dim_;
  int embedded_action_dim_;
  
  // 嵌入模式的操作统计
  std::unordered_map<uint32_t, uint64_t> embedded_cf_inserts_;
  std::unordered_map<uint32_t, uint64_t> embedded_cf_updates_;
  
  std::unordered_map<uint32_t, ColumnFamilyHandle*> cf_handles_;
  std::unordered_map<uint32_t, uint64_t> cf_operations_count_;
  std::unordered_map<uint32_t, uint64_t> total_operations_count_;
  mutable std::mutex mutex_;
  std::unique_ptr<std::thread> monitoring_thread_;
  std::atomic<bool> stop_monitoring_;
  uint64_t last_ops_count_;
  std::chrono::time_point<std::chrono::high_resolution_clock> last_time_;
  
  // 任务完成相关的成员变量
  std::condition_variable task_complete_cv_;
  bool task_complete_ = false;
  
  // 记录最近的延迟数据
  std::vector<double> recent_latencies_;
  
  // 当前任务ID（用于嵌入模式的训练频率检查）
  uint32_t current_task_id_;
  
  // 嵌入模式后台分配线程：与主线程并行，仅做训练+应用分配，主线程不阻塞
  std::queue<TaskCompletionData> allocation_queue_;
  std::mutex allocation_queue_mutex_;
  std::condition_variable allocation_cv_;
  DB* background_db_ = nullptr;
  std::unique_ptr<std::thread> allocation_worker_thread_;
  std::atomic<bool> stop_allocation_worker_{false};
  std::mutex embedded_worker_mutex_;
  FILE* embedded_worker_in_ = nullptr;
  FILE* embedded_worker_out_ = nullptr;
  int embedded_worker_pid_ = -1;
  bool embedded_worker_running_ = false;
  
  // 单例实例
  static RLMAMLTManager* instance_;
};

}  // namespace ROCKSDB_NAMESPACE 
