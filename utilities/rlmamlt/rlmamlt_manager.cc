#include "rocksdb/rlmamlt.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <condition_variable>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdio>
#include <cstring>
#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "db/column_family.h"
#include "db/db_impl/db_impl.h"
#include "rocksdb/env.h"
#include "rocksdb/options.h"
#include "rocksdb/status.h"

namespace ROCKSDB_NAMESPACE {

// 定义单例实例
RLMAMLTManager* RLMAMLTManager::instance_ = nullptr;

// 全局日志文件流
static std::ofstream manager_log_file;
static std::mutex manager_log_mutex;

// 初始化管理器日志文件
void InitializeManagerLogFile() {
  std::lock_guard<std::mutex> lock(manager_log_mutex);
  if (!manager_log_file.is_open()) {
    auto now = std::chrono::system_clock::now();
    auto time_t_val = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << "/tmp/rlmamlt_manager_" << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".log";
    manager_log_file.open(ss.str(), std::ios::app);
  }
}

// 写入管理器日志文件
void WriteManagerLog(const std::string& message) {
  std::lock_guard<std::mutex> lock(manager_log_mutex);
  if (manager_log_file.is_open()) {
    auto now = std::chrono::system_clock::now();
    auto time_t_val = std::chrono::system_clock::to_time_t(now);
    manager_log_file << "[" << std::put_time(std::localtime(&time_t_val), "%Y-%m-%d %H:%M:%S") << "] " << message << std::endl;
    manager_log_file.flush();
  }
}

RLMAMLTManager* RLMAMLTManager::GetInstance() {
  if (instance_ == nullptr) {
    instance_ = new RLMAMLTManager();
  }
  return instance_;
}

RLMAMLTManager::RLMAMLTManager()
    : client_(nullptr),
      use_embedded_mode_(false),
      embedded_state_dim_(10),
      embedded_action_dim_(10),
      stop_monitoring_(false),
      last_ops_count_(0),
      last_time_(std::chrono::high_resolution_clock::now()),
      task_complete_(false),
      current_task_id_(0) {}

RLMAMLTManager::~RLMAMLTManager() {
  StopPerformanceMonitoring();
  StopBackgroundAllocationWorker();
  if (client_) {
    client_->Close();
  }
}

Status RLMAMLTManager::Initialize(const std::string& server_ip, int server_port) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  use_embedded_mode_ = false;
  
  if (!client_) {
    client_.reset(new RLMAMLTClient(server_ip, server_port));
    return client_->Connect();
  }
  
  return Status::OK();
}

Status RLMAMLTManager::InitializeEmbedded(int state_dim, int action_dim) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  use_embedded_mode_ = true;
  embedded_state_dim_ = state_dim;
  embedded_action_dim_ = action_dim;
  
  // 初始化操作统计
  embedded_cf_inserts_.clear();
  embedded_cf_updates_.clear();
  
  WriteManagerLog("初始化嵌入模式: state_dim=" + std::to_string(state_dim) + 
                  ", action_dim=" + std::to_string(action_dim));
  
  return Status::OK();
}

void RLMAMLTManager::RegisterColumnFamily(uint32_t cf_id, ColumnFamilyHandle* cf_handle) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (cf_handle) {
    cf_handles_[cf_id] = cf_handle;
    cf_operations_count_[cf_id] = 0;
    total_operations_count_[cf_id] = 0;
    
    if (client_) {
      auto* cfd = static_cast_with_check<ColumnFamilyHandleImpl>(cf_handle)->cfd();
      if (cfd) {
        const auto& mutable_cf_options = cfd->GetLatestMutableCFOptions();
        client_->ReportTreeStats(cf_id, 0, mutable_cf_options.write_buffer_size);
      }
    }
  }
}

void RLMAMLTManager::UnregisterColumnFamily(uint32_t cf_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  cf_handles_.erase(cf_id);
  cf_operations_count_.erase(cf_id);
  total_operations_count_.erase(cf_id);
}

void RLMAMLTManager::ReportOperation(const std::string& operation_type, uint32_t cf_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (use_embedded_mode_) {
    // 嵌入模式：只更新本地统计
    cf_operations_count_[cf_id]++;
    total_operations_count_[cf_id]++;
    
    if (operation_type == "insert") {
      embedded_cf_inserts_[cf_id]++;
    } else if (operation_type == "update") {
      embedded_cf_updates_[cf_id]++;
    }
  } else {
    // Socket模式：发送到服务器
    if (client_) {
      client_->ReportOperation(operation_type, cf_id);
    }
    
    // 更新操作计数
    cf_operations_count_[cf_id]++;
    total_operations_count_[cf_id]++;
  }
}

void RLMAMLTManager::ReportLatency(double latency_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (use_embedded_mode_) {
    // 嵌入模式：保留最近10个任务的延迟
    // 原因：
    // 1. Reward计算需要当前任务的延迟（不是平均值）
    // 2. 保留少量历史数据可用于平滑处理或统计分析
    // 3. 10个任务的开销：10 * 8字节 = 80字节，非常小
    // 4. 如果任务数 <= 10，可以反映所有任务的延迟
    recent_latencies_.push_back(latency_ms);
    if (recent_latencies_.size() > 10) {
      recent_latencies_.erase(recent_latencies_.begin());
    }
  }
  // Socket模式下延迟通过ReportPerformanceMetrics报告，不需要单独处理
}

Status RLMAMLTManager::UpdateMemoryAllocation(DB* db) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (!db) {
    std::cerr << "数据库未初始化" << std::endl;
    return Status::InvalidArgument("数据库未初始化");
  }
  
  if (!use_embedded_mode_ && !client_) {
    std::cerr << "客户端未初始化" << std::endl;
    return Status::InvalidArgument("客户端未初始化");
  }
  
  try {
    // 初始化日志文件
    InitializeManagerLogFile();
    
    // 获取所有Column Family的ID
    std::vector<uint32_t> cf_ids;
    for (const auto& pair : cf_handles_) {
      cf_ids.push_back(pair.first);
    }
    std::sort(cf_ids.begin(), cf_ids.end());
    
    WriteManagerLog("当前注册的CF数量: " + std::to_string(cf_ids.size()));
    for (uint32_t cf_id : cf_ids) {
      WriteManagerLog("注册的CF ID: " + std::to_string(cf_id));
    }
    
    if (cf_ids.empty()) {
      std::cerr << "没有需要调整的Column Family" << std::endl;
      WriteManagerLog("错误: 没有注册的Column Family");
      return Status::OK();
    }
    
    // 获取内存分配建议
    WriteManagerLog("请求内存分配建议...");
    std::unordered_map<uint32_t, double> allocations;
    Status s;
    
    if (use_embedded_mode_) {
      s = GetEmbeddedAllocation(cf_ids, &allocations);
    } else {
      if (!client_) {
        return Status::InvalidArgument("客户端未初始化");
      }
      s = client_->GetMemoryAllocation(cf_ids, &allocations);
    }
    
    if (!s.ok()) {
      std::cerr << "获取内存分配建议失败: " << s.ToString() << std::endl;
      return s;
    }
    
    if (allocations.empty()) {
      std::cerr << "未收到有效的内存分配建议" << std::endl;
      return Status::InvalidArgument("未收到有效的内存分配建议");
    }
    
    WriteManagerLog("收到内存分配建议，CF数量: " + std::to_string(allocations.size()));
    for (const auto& pair : allocations) {
      WriteManagerLog("CF " + std::to_string(pair.first) + " 分配比例: " + std::to_string(pair.second));
    }
    
    // 验证和修正分配比例
    double total_ratio = 0.0;
    for (const auto& pair : allocations) {
      total_ratio += pair.second;
    }
    
    WriteManagerLog("原始分配比例总和: " + std::to_string(total_ratio));
    
    // 如果总和不为1，进行归一化
    if (total_ratio > 0.0 && std::abs(total_ratio - 1.0) > 0.01) {
      WriteManagerLog("分配比例总和不为1，进行归一化...");
      for (auto& pair : allocations) {
        pair.second /= total_ratio;
        WriteManagerLog("归一化后 CF " + std::to_string(pair.first) + " 分配比例: " + std::to_string(pair.second));
      }
    }
    
    // 设置固定的总内存预算为
    const size_t DB_WRITE_BUFFER_SIZE = 32ULL * 1024 * 1024; // 总DB写缓冲区大小
    WriteManagerLog("固定总DB写缓冲区大小: " + std::to_string(DB_WRITE_BUFFER_SIZE));
    
    // 应用内存分配
    WriteManagerLog("应用内存分配...");
    for (const auto& pair : allocations) {
      uint32_t cf_id = pair.first;
      double ratio = pair.second;
      
      auto it = cf_handles_.find(cf_id);
      if (it != cf_handles_.end()) {
        auto* cf_handle = it->second;
        auto* cfd = static_cast_with_check<ColumnFamilyHandleImpl>(cf_handle)->cfd();
        if (cfd) {
          // ratio 是每棵树的write buffer size占比
          // 计算每棵树的write_buffer_size = 占比 × 总DB写缓冲区大小
          size_t new_write_buffer_size = static_cast<size_t>(ratio * DB_WRITE_BUFFER_SIZE);
          
          // 确保不小于最小值，不大于最大值
          const size_t MIN_WRITE_BUFFER_SIZE = 64 * 1024;  // 64KB
          const size_t MAX_WRITE_BUFFER_SIZE = DB_WRITE_BUFFER_SIZE;  // 不超过总预算
          
          if (new_write_buffer_size < MIN_WRITE_BUFFER_SIZE) {
            new_write_buffer_size = MIN_WRITE_BUFFER_SIZE;
          }
          if (new_write_buffer_size > MAX_WRITE_BUFFER_SIZE) {
            new_write_buffer_size = MAX_WRITE_BUFFER_SIZE;
          }
          
          // Pre-flush 保护 (异步, 对标 bayesian_v2 的 ApplyAllocationToDB):
          //   如果新阈值 < 当前 active memtable 大小, 发起 wait=false Flush 把它排进队列,
          //   立即 SetOptions. 下次 Put 让 memtable 超新阈值时自然 switch 到新 memtable,
          //   max_write_buffer_number=3 的 slot 冗余 + 后台 flush 并发消化, 避免主线程 stall.
          uint64_t cur_mt_size = 0;
          db->GetIntProperty(cf_handle, "rocksdb.cur-size-active-mem-table", &cur_mt_size);
          if (cur_mt_size > new_write_buffer_size) {
            FlushOptions fo;
            fo.wait = false;
            fo.allow_write_stall = true;
            Status fs = db->Flush(fo, cf_handle);
            if (!fs.ok()) {
              WriteManagerLog("警告: 异步 pre-flush CF " + std::to_string(cf_id) + " 失败: " + fs.ToString());
            }
          }

          // 创建新选项
          std::unordered_map<std::string, std::string> new_options;
          new_options["write_buffer_size"] = std::to_string(new_write_buffer_size);
          // target_file_size_base 等于 write_buffer_size
          new_options["target_file_size_base"] = std::to_string(new_write_buffer_size);
          // max_bytes_for_level_base 等于 8 * target_file_size_base
          new_options["max_bytes_for_level_base"] = std::to_string(new_write_buffer_size * 8);

          // 设置新选项
          std::string log_msg = "设置Column Family " + std::to_string(cf_id) +
                               " 的write_buffer_size为 " + std::to_string(new_write_buffer_size) +
                               " (总内存比例: " + std::to_string(ratio) + ")";
          WriteManagerLog(log_msg);
          s = db->SetOptions(cf_handle, new_options);
          if (!s.ok()) {
            std::cerr << "设置Column Family " << cf_id << " 的选项失败: " 
                      << s.ToString() << std::endl;
            return s;
          }
          
          // 重新报告LSM树统计信息（仅在socket模式）
          if (!use_embedded_mode_ && client_) {
            client_->ReportTreeStats(cf_id, 0, new_write_buffer_size);
          }
        }
      } else {
        WriteManagerLog("警告: 未找到CF ID " + std::to_string(cf_id) + " 的句柄");
      }
    }
    
    WriteManagerLog("内存分配更新完成");
    return Status::OK();
  } catch (const std::exception& e) {
    std::cerr << "更新内存分配时发生异常: " << e.what() << std::endl;
    return Status::IOError("更新内存分配时发生异常");
  }
}

Status RLMAMLTManager::ApplyAllocationsToDB(
    DB* db,
    const std::unordered_map<uint32_t, double>& allocations,
    bool log_apply_details) {
  const size_t DB_WRITE_BUFFER_SIZE = 32ULL * 1024 * 1024;
  const size_t MIN_WRITE_BUFFER_SIZE = 64 * 1024;
  const size_t MAX_WRITE_BUFFER_SIZE = DB_WRITE_BUFFER_SIZE;
  std::unordered_map<uint32_t, ColumnFamilyHandle*> handles_copy;
  bool use_embedded = false;
  bool has_client = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    handles_copy = cf_handles_;
    use_embedded = use_embedded_mode_;
    has_client = (client_ != nullptr);
  }
  if (log_apply_details) {
    WriteManagerLog("应用内存分配...");
  }
  for (const auto& pair : allocations) {
    uint32_t cf_id = pair.first;
    double ratio = pair.second;
    auto it = handles_copy.find(cf_id);
    if (it == handles_copy.end()) continue;
    ColumnFamilyHandle* cf_handle = it->second;
    auto* cfd = static_cast_with_check<ColumnFamilyHandleImpl>(cf_handle)->cfd();
    if (!cfd) continue;
    size_t new_write_buffer_size = static_cast<size_t>(ratio * DB_WRITE_BUFFER_SIZE);
    if (new_write_buffer_size < MIN_WRITE_BUFFER_SIZE) new_write_buffer_size = MIN_WRITE_BUFFER_SIZE;
    if (new_write_buffer_size > MAX_WRITE_BUFFER_SIZE) new_write_buffer_size = MAX_WRITE_BUFFER_SIZE;

    // Pre-flush 保护 (异步, 与上面 UpdateMemoryAllocation 一致):
    //   新 wb < 当前 memtable 大小时发起 wait=false Flush, 避免下次 Put 立刻超阈 → stall
    uint64_t cur_mt_size = 0;
    db->GetIntProperty(cf_handle, "rocksdb.cur-size-active-mem-table", &cur_mt_size);
    if (cur_mt_size > new_write_buffer_size) {
      FlushOptions fo;
      fo.wait = false;
      fo.allow_write_stall = true;
      Status fs = db->Flush(fo, cf_handle);
      if (!fs.ok() && log_apply_details) {
        WriteManagerLog("警告: ApplyAllocationsToDB 异步 pre-flush CF " +
                        std::to_string(cf_id) + " 失败: " + fs.ToString());
      }
    }

    std::unordered_map<std::string, std::string> new_options;
    new_options["write_buffer_size"] = std::to_string(new_write_buffer_size);
    new_options["target_file_size_base"] = std::to_string(new_write_buffer_size);
    new_options["max_bytes_for_level_base"] = std::to_string(new_write_buffer_size * 8);
    Status s = db->SetOptions(cf_handle, new_options);
    if (!s.ok()) {
      WriteManagerLog("ApplyAllocationsToDB: CF " + std::to_string(cf_id) + " SetOptions 失败");
      return s;
    }
    if (log_apply_details) {
      std::string log_msg = "设置Column Family " + std::to_string(cf_id) +
                           " 的write_buffer_size为 " + std::to_string(new_write_buffer_size) +
                           " (总内存比例: " + std::to_string(ratio) + ")";
      WriteManagerLog(log_msg);
    }
    if (!use_embedded && has_client && client_) {
      client_->ReportTreeStats(cf_id, 0, new_write_buffer_size);
    }
  }
  if (log_apply_details) {
    WriteManagerLog("内存分配更新完成");
  }
  return Status::OK();
}

void RLMAMLTManager::LogEmbeddedAllocationDetails(
    uint32_t task_id,
    const std::unordered_map<uint32_t, double>& allocations) {
  InitializeManagerLogFile();
  WriteManagerLog("[副线程] 任务 " + std::to_string(task_id) + " 收到内存分配建议，CF数量: " +
                  std::to_string(allocations.size()));
  for (const auto& pair : allocations) {
    WriteManagerLog("CF " + std::to_string(pair.first) + " 分配比例: " + std::to_string(pair.second));
  }
  double total_ratio = 0.0;
  for (const auto& pair : allocations) total_ratio += pair.second;
  WriteManagerLog("原始分配比例总和: " + std::to_string(total_ratio));
  const size_t DB_WRITE_BUFFER_SIZE = 32ULL * 1024 * 1024;
  WriteManagerLog("固定总DB写缓冲区大小: " + std::to_string(DB_WRITE_BUFFER_SIZE));
}

static std::string FormatWallClockString() {
  auto now = std::chrono::system_clock::now();
  auto time_t_val = std::chrono::system_clock::to_time_t(now);
  std::ostringstream oss;
  oss << std::put_time(std::localtime(&time_t_val), "%Y-%m-%d %H:%M:%S");
  return oss.str();
}

void RLMAMLTManager::LogEmbeddedMainThreadWriteStart(uint32_t task_id) {
  InitializeManagerLogFile();
  WriteManagerLog("[主线程] 任务 " + std::to_string(task_id) + " 数据写入开始 (wall clock: " +
                  FormatWallClockString() + ")");
}

void RLMAMLTManager::LogEmbeddedMainThreadWriteEnd(uint32_t task_id, double write_elapsed_sec) {
  InitializeManagerLogFile();
  WriteManagerLog("[主线程] 任务 " + std::to_string(task_id) + " 数据写入结束 (wall clock: " +
                  FormatWallClockString() + "), 本任务纯写入耗时: " + std::to_string(write_elapsed_sec) + " 秒");
}

Status RLMAMLTManager::ParseAllocationsFromResponse(
    const std::string& response,
    std::unordered_map<uint32_t, double>* allocations) {
  allocations->clear();
  size_t alloc_pos = response.find("\"allocations\"");
  if (alloc_pos == std::string::npos) {
    return Status::InvalidArgument("响应中未找到allocations字段");
  }
  size_t start_pos = response.find('{', alloc_pos);
  if (start_pos == std::string::npos) {
    return Status::InvalidArgument("无效的JSON响应");
  }
  size_t pos = start_pos + 1;
  while (pos < response.length()) {
    while (pos < response.length() &&
           (response[pos] == ' ' || response[pos] == '\n' || response[pos] == '\t')) pos++;
    if (pos >= response.length() || response[pos] == '}') break;
    if (response[pos] != '"') break;
    size_t key_start = pos + 1;
    size_t key_end = response.find('"', key_start);
    if (key_end == std::string::npos) break;
    std::string key_str = response.substr(key_start, key_end - key_start);
    uint32_t cf_id = static_cast<uint32_t>(std::stoul(key_str));
    pos = key_end + 1;
    while (pos < response.length() && response[pos] != ':') pos++;
    if (pos >= response.length()) break;
    pos++;
    while (pos < response.length() &&
           (response[pos] == ' ' || response[pos] == '\n' || response[pos] == '\t')) pos++;
    size_t value_end = pos;
    while (value_end < response.length() &&
           response[value_end] != ',' && response[value_end] != '}') value_end++;
    std::string value_str = response.substr(pos, value_end - pos);
    (*allocations)[cf_id] = std::stod(value_str);
    pos = value_end;
    if (pos < response.length() && response[pos] == ',') pos++;
  }
  if (allocations->empty()) {
    return Status::InvalidArgument("allocations为空");
  }
  return Status::OK();
}

Status RLMAMLTManager::StartEmbeddedPythonWorker() {
  std::lock_guard<std::mutex> lock(embedded_worker_mutex_);
  if (embedded_worker_running_) {
    return Status::OK();
  }
#ifdef _WIN32
  return Status::NotSupported("Windows暂不支持常驻Python worker");
#else
  std::string script_paths[] = {
      "./rlmamlt_embedded.py", "rlmamlt_embedded.py", "../rlmamlt_embedded.py"};
  std::string script_path;
  for (const auto& path : script_paths) {
    std::ifstream test_file(path);
    if (test_file.good()) {
      script_path = path;
      break;
    }
  }
  if (script_path.empty()) {
    return Status::NotFound("未找到rlmamlt_embedded.py");
  }

  int to_child[2];
  int from_child[2];
  if (pipe(to_child) != 0 || pipe(from_child) != 0) {
    return Status::IOError("创建pipe失败");
  }

  pid_t pid = fork();
  if (pid < 0) {
    close(to_child[0]);
    close(to_child[1]);
    close(from_child[0]);
    close(from_child[1]);
    return Status::IOError("fork失败");
  }

  if (pid == 0) {
    dup2(to_child[0], STDIN_FILENO);
    dup2(from_child[1], STDOUT_FILENO);
    close(to_child[0]);
    close(to_child[1]);
    close(from_child[0]);
    close(from_child[1]);
    execlp("python3", "python3", script_path.c_str(), "--worker", static_cast<char*>(nullptr));
    _exit(1);
  }

  close(to_child[0]);
  close(from_child[1]);
  embedded_worker_in_ = fdopen(to_child[1], "w");
  embedded_worker_out_ = fdopen(from_child[0], "r");
  if (!embedded_worker_in_ || !embedded_worker_out_) {
    if (embedded_worker_in_) fclose(embedded_worker_in_);
    if (embedded_worker_out_) fclose(embedded_worker_out_);
    kill(pid, SIGTERM);
    waitpid(pid, nullptr, 0);
    return Status::IOError("fdopen失败");
  }
  setvbuf(embedded_worker_in_, nullptr, _IONBF, 0);
  setvbuf(embedded_worker_out_, nullptr, _IONBF, 0);
  embedded_worker_pid_ = static_cast<int>(pid);
  embedded_worker_running_ = true;
  WriteManagerLog("已启动常驻Python worker");
  return Status::OK();
#endif
}

void RLMAMLTManager::StopEmbeddedPythonWorker() {
  std::lock_guard<std::mutex> lock(embedded_worker_mutex_);
  if (!embedded_worker_running_) {
    return;
  }
#ifndef _WIN32
  if (embedded_worker_in_) {
    fprintf(embedded_worker_in_, "{\"cmd\":\"shutdown\"}\n");
    fflush(embedded_worker_in_);
  }
  if (embedded_worker_in_) {
    fclose(embedded_worker_in_);
    embedded_worker_in_ = nullptr;
  }
  if (embedded_worker_out_) {
    fclose(embedded_worker_out_);
    embedded_worker_out_ = nullptr;
  }
  if (embedded_worker_pid_ > 0) {
    waitpid(static_cast<pid_t>(embedded_worker_pid_), nullptr, 0);
  }
  embedded_worker_pid_ = -1;
  embedded_worker_running_ = false;
  WriteManagerLog("已停止常驻Python worker");
#endif
}

Status RLMAMLTManager::SendEmbeddedWorkerRequest(const std::string& json_data,
                                                 std::string* response) {
  response->clear();
  Status s = StartEmbeddedPythonWorker();
  if (!s.ok()) {
    return s;
  }
#ifdef _WIN32
  return Status::NotSupported("Windows暂不支持常驻Python worker");
#else
  std::lock_guard<std::mutex> lock(embedded_worker_mutex_);
  if (!embedded_worker_running_ || !embedded_worker_in_ || !embedded_worker_out_) {
    return Status::IOError("常驻Python worker未就绪");
  }
  fprintf(embedded_worker_in_, "%s\n", json_data.c_str());
  fflush(embedded_worker_in_);
  char buffer[8192];
  if (fgets(buffer, sizeof(buffer), embedded_worker_out_) == nullptr) {
    return Status::IOError("读取常驻Python worker响应失败");
  }
  *response = buffer;
  return Status::OK();
#endif
}

// 调用 Python 脚本并解析 allocations 响应（供 GetEmbeddedAllocation 与 GetEmbeddedAllocationWithData 共用）
static Status RunEmbeddedPythonScript(const std::string& json_data,
                                      std::unordered_map<uint32_t, double>* allocations) {
  std::string script_paths[] = {
    "./rlmamlt_embedded.py", "rlmamlt_embedded.py", "../rlmamlt_embedded.py"
  };
  std::string command;
  bool script_found = false;
  for (const auto& path : script_paths) {
    std::ifstream test_file(path);
    if (test_file.good()) {
      command = "python3 " + path + " '" + json_data + "'";
      script_found = true;
      break;
    }
  }
  if (!script_found) {
    command = "python3 ./rlmamlt_embedded.py '" + json_data + "'";
    WriteManagerLog("警告: 未找到rlmamlt_embedded.py，使用默认路径");
  }
  FILE* pipe = popen(command.c_str(), "r");
  if (!pipe) return Status::IOError("无法启动Python脚本");
  char buffer[4096];
  std::string response;
  while (fgets(buffer, sizeof(buffer), pipe) != nullptr) response += buffer;
  int status = pclose(pipe);
  if (status != 0) return Status::InvalidArgument("Python脚本执行失败");
  size_t alloc_pos = response.find("\"allocations\"");
  if (alloc_pos == std::string::npos) return Status::InvalidArgument("响应中未找到allocations字段");
  size_t start_pos = response.find('{', alloc_pos);
  if (start_pos == std::string::npos) return Status::InvalidArgument("无效的JSON响应");
  size_t pos = start_pos + 1;
  while (pos < response.length()) {
    while (pos < response.length() &&
           (response[pos] == ' ' || response[pos] == '\n' || response[pos] == '\t')) pos++;
    if (pos >= response.length() || response[pos] == '}') break;
    if (response[pos] != '"') break;
    size_t key_start = pos + 1;
    size_t key_end = response.find('"', key_start);
    if (key_end == std::string::npos) break;
    std::string key_str = response.substr(key_start, key_end - key_start);
    uint32_t cf_id = static_cast<uint32_t>(std::stoul(key_str));
    pos = key_end + 1;
    while (pos < response.length() && response[pos] != ':') pos++;
    if (pos >= response.length()) break;
    pos++;
    while (pos < response.length() &&
           (response[pos] == ' ' || response[pos] == '\n' || response[pos] == '\t')) pos++;
    size_t value_end = pos;
    while (value_end < response.length() &&
           response[value_end] != ',' && response[value_end] != '}') value_end++;
    std::string value_str = response.substr(pos, value_end - pos);
    (*allocations)[cf_id] = std::stod(value_str);
    pos = value_end;
    if (pos < response.length() && response[pos] == ',') pos++;
  }
  return Status::OK();
}

double RLMAMLTManager::GetColumnFamilyWriteRatio(uint32_t cf_id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  
  uint64_t total_operations = 0;
  for (const auto& pair : cf_operations_count_) {
    total_operations += pair.second;
  }
  
  if (total_operations == 0) {
    return 0.0;
  }
  
  auto it = cf_operations_count_.find(cf_id);
  if (it != cf_operations_count_.end()) {
    return static_cast<double>(it->second) / static_cast<double>(total_operations);
  }
  
  return 0.0;
}

void RLMAMLTManager::StartPerformanceMonitoring(DB* db) {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (monitoring_thread_) {
    return;  // 已经在监控
  }
  
  stop_monitoring_ = false;
  monitoring_thread_.reset(new std::thread(
      &RLMAMLTManager::PerformanceMonitoringThread, this, db));
}

void RLMAMLTManager::StopPerformanceMonitoring() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!monitoring_thread_) {
      return;  // 没有在监控
    }
    stop_monitoring_ = true;
  }
  
  if (monitoring_thread_->joinable()) {
    monitoring_thread_->join();
  }
  
  monitoring_thread_.reset();
}

void RLMAMLTManager::PerformanceMonitoringThread(DB* db) {
  std::cout << "Step into PerformanceMonitoringThread" << std::endl;
  while (!stop_monitoring_) {
    // 等待任务完成信号，添加超时机制
    std::cout << "性能监控线程即将加锁" << std::endl;
    std::unique_lock<std::mutex> lock(mutex_);
    std::cout << "性能监控线程等待任务完成信号..." << std::endl;
    
    // 使用wait_for添加超时机制
    if (!task_complete_cv_.wait_for(lock, std::chrono::seconds(60), 
        [this] { return task_complete_ || stop_monitoring_; })) {
      std::cerr << "等待任务完成信号超时（60秒）" << std::endl;
      continue;
    }
    
    if (stop_monitoring_) {
      std::cout << "性能监控线程收到停止信号" << std::endl;
      break;
    }
    
    std::cout << "性能监控线程收到任务完成信号" << std::endl;
    
    // 重置任务完成标志
    task_complete_ = false;
    
    // 释放锁，让其他线程有机会执行
    lock.unlock();
    
    try {
      // 更新性能指标
      std::cout << "更新性能指标..." << std::endl;
      UpdatePerformanceMetrics(db);
      
      // 更新内存分配
      std::cout << "更新内存分配..." << std::endl;
      Status s = UpdateMemoryAllocation(db);
      if (!s.ok()) {
        std::cerr << "更新内存分配失败: " << s.ToString() << std::endl;
        // 继续执行，不中断
      }
      
      // 重新获取锁来更新操作计数
      lock.lock();
      std::cout << "重置操作计数..." << std::endl;
      for (auto& pair : cf_operations_count_) {
        pair.second = 0;
      }
      lock.unlock();
      
      std::cout << "性能监控线程完成一轮处理" << std::endl;
    } catch (const std::exception& e) {
      std::cerr << "性能监控线程发生异常: " << e.what() << std::endl;
      // 继续执行，不中断
    }
  }
}

void RLMAMLTManager::UpdatePerformanceMetrics(DB* db) {
  if (!db) {
    std::cerr << "数据库未初始化" << std::endl;
    return;
  }
  
  if (use_embedded_mode_) {
    // 嵌入模式：只更新本地统计，不需要发送到服务器
    return;
  }
  
  if (!client_) {
    std::cerr << "客户端未初始化" << std::endl;
    return;
  }
  
  try {
    // 计算吞吐量
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(
        now - last_time_).count();
    
    if (duration > 0) {
      uint64_t ops_diff = 0;
      for (const auto& pair : cf_operations_count_) {
        ops_diff += pair.second;
      }
      
      double throughput = static_cast<double>(ops_diff) / duration;
      
      // 计算平均延迟
      double latency = 0.0;
      if (!recent_latencies_.empty()) {
        latency = std::accumulate(recent_latencies_.begin(), 
                                recent_latencies_.end(), 0.0) / 
                 recent_latencies_.size();
      }
      
      // 尝试重连服务器
      if (!client_->IsConnected()) {
        std::cout << "尝试重新连接RLMAMLT服务器..." << std::endl;
        Status s = client_->Connect();
        if (!s.ok()) {
          std::cerr << "重新连接失败: " << s.ToString() << std::endl;
          return;
        }
      }
      
      // 报告性能指标，最多重试3次
      int retry_count = 0;
      Status s;
      while (retry_count < 3) {
        s = client_->ReportPerformanceMetrics(throughput, latency);
        if (s.ok()) {
          break;
        }
        std::cerr << "报告性能指标失败(尝试 " << (retry_count + 1) << "/3): " 
                  << s.ToString() << std::endl;
        retry_count++;
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }
      
      if (!s.ok()) {
        std::cerr << "报告性能指标最终失败: " << s.ToString() << std::endl;
        return;
      }
    }
    
    last_time_ = now;
    last_ops_count_ = 0;
    for (const auto& pair : cf_operations_count_) {
      last_ops_count_ += pair.second;
    }
    
  } catch (const std::exception& e) {
    std::cerr << "更新性能指标时发生异常: " << e.what() << std::endl;
  }
}

// 添加任务完成通知方法
void RLMAMLTManager::NotifyTaskComplete() {
  std::lock_guard<std::mutex> lock(mutex_);
  task_complete_ = true;
  task_complete_cv_.notify_all();
  WriteManagerLog("任务完成信号已发送");
}

Status RLMAMLTManager::UpdateTaskId(uint32_t task_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  current_task_id_ = task_id;
  
  if (use_embedded_mode_) {
    // 嵌入模式：保存任务ID，将在GetEmbeddedAllocation中传递给Python脚本
    WriteManagerLog("任务ID更新（嵌入模式）: " + std::to_string(task_id));
    return Status::OK();
  }
  
  if (!client_) {
    return Status::InvalidArgument("RLMAMLT客户端未初始化");
  }
  
  Status s = client_->UpdateTaskId(task_id);
  if (s.ok()) {
    WriteManagerLog("任务ID更新成功: " + std::to_string(task_id));
  } else {
    WriteManagerLog("任务ID更新失败: " + s.ToString());
  }
  return s;
}

Status RLMAMLTManager::GetEmbeddedAllocation(
    const std::vector<uint32_t>& cf_ids,
    std::unordered_map<uint32_t, double>* allocations) {
  
  try {
    // 计算性能指标
    auto now = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(
        now - last_time_).count();
    
    double throughput = 0.0;
    if (duration > 0) {
      uint64_t ops_diff = 0;
      for (const auto& pair : cf_operations_count_) {
        ops_diff += pair.second;
      }
      throughput = static_cast<double>(ops_diff) / duration;
    }
    
    // 获取当前任务的延迟（使用最近一个任务的延迟，而不是平均值）
    // 原因：reward计算需要当前任务的延迟，用于与前一个任务比较
    double latency = 0.0;
    if (!recent_latencies_.empty()) {
      // 使用最近一个任务的延迟（最后一个元素）
      latency = recent_latencies_.back();
      // 如果需要平滑处理，可以使用平均值：
      // latency = std::accumulate(recent_latencies_.begin(), 
      //                          recent_latencies_.end(), 0.0) / 
      //          recent_latencies_.size();
    }
    
    // 构建JSON数据
    std::ostringstream json_data;
    json_data << "{";
    json_data << "\"state_dim\":" << embedded_state_dim_ << ",";
    json_data << "\"action_dim\":" << embedded_action_dim_ << ",";
    json_data << "\"throughput\":" << throughput << ",";
    json_data << "\"latency\":" << latency << ",";
    
    // CF操作计数
    json_data << "\"cf_operations\":[";
    uint64_t total_ops = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(cf_ids.size()); ++i) {
      if (i > 0) json_data << ",";
      uint64_t count = cf_operations_count_[cf_ids[i]];
      json_data << count;
      total_ops += count;
    }
    json_data << "],";
    
    // CF插入计数
    json_data << "\"cf_inserts\":[";
    for (uint32_t i = 0; i < static_cast<uint32_t>(cf_ids.size()); ++i) {
      if (i > 0) json_data << ",";
      json_data << embedded_cf_inserts_[cf_ids[i]];
    }
    json_data << "],";
    
    // CF更新计数
    json_data << "\"cf_updates\":[";
    for (uint32_t i = 0; i < static_cast<uint32_t>(cf_ids.size()); ++i) {
      if (i > 0) json_data << ",";
      json_data << embedded_cf_updates_[cf_ids[i]];
    }
    json_data << "],";
    // 显式传递CF ID顺序，避免Python侧按数组下标误解为真实CF ID
    json_data << "\"cf_ids\":[";
    for (uint32_t i = 0; i < static_cast<uint32_t>(cf_ids.size()); ++i) {
      if (i > 0) json_data << ",";
      json_data << cf_ids[i];
    }
    json_data << "],";
    
    json_data << "\"total_ops\":" << total_ops << ",";
    json_data << "\"task_id\":" << current_task_id_;
    json_data << "}";
    
    std::string response;
    Status worker_status = SendEmbeddedWorkerRequest(json_data.str(), &response);
    if (worker_status.ok()) {
      return ParseAllocationsFromResponse(response, allocations);
    }
    WriteManagerLog("常驻Python worker请求失败，回退到单次脚本调用: " + worker_status.ToString());
    return RunEmbeddedPythonScript(json_data.str(), allocations);
    
  } catch (const std::exception& e) {
    return Status::IOError("解析Python响应时发生异常: " + std::string(e.what()));
  }
}

Status RLMAMLTManager::GetEmbeddedAllocationWithData(
    const std::vector<uint32_t>& cf_ids,
    const TaskCompletionData& data,
    std::unordered_map<uint32_t, double>* allocations) {
  try {
    std::ostringstream json_data;
    json_data << "{";
    json_data << "\"state_dim\":" << embedded_state_dim_ << ",";
    json_data << "\"action_dim\":" << embedded_action_dim_ << ",";
    json_data << "\"throughput\":" << data.throughput << ",";
    json_data << "\"latency\":" << data.latency_ms << ",";
    json_data << "\"cf_operations\":[";
    for (size_t i = 0; i < cf_ids.size(); ++i) {
      if (i > 0) json_data << ",";
      auto it = data.cf_operations.find(cf_ids[i]);
      json_data << (it != data.cf_operations.end() ? it->second : 0ULL);
    }
    json_data << "],\"cf_inserts\":[";
    for (size_t i = 0; i < cf_ids.size(); ++i) {
      if (i > 0) json_data << ",";
      auto it = data.cf_inserts.find(cf_ids[i]);
      json_data << (it != data.cf_inserts.end() ? it->second : 0ULL);
    }
    json_data << "],\"cf_updates\":[";
    for (size_t i = 0; i < cf_ids.size(); ++i) {
      if (i > 0) json_data << ",";
      auto it = data.cf_updates.find(cf_ids[i]);
      json_data << (it != data.cf_updates.end() ? it->second : 0ULL);
    }
    json_data << "],\"cf_ids\":[";
    for (size_t i = 0; i < cf_ids.size(); ++i) {
      if (i > 0) json_data << ",";
      json_data << cf_ids[i];
    }
    json_data << "],\"total_ops\":" << data.total_ops << ",\"task_id\":" << data.task_id
              << ",\"latency_p50\":" << data.latency_p50_ms
              << ",\"latency_p95\":" << data.latency_p95_ms
              << ",\"latency_p99\":" << data.latency_p99_ms << "}";
    std::string response;
    Status worker_status = SendEmbeddedWorkerRequest(json_data.str(), &response);
    if (worker_status.ok()) {
      return ParseAllocationsFromResponse(response, allocations);
    }
    WriteManagerLog("常驻Python worker请求失败，回退到单次脚本调用: " + worker_status.ToString());
    return RunEmbeddedPythonScript(json_data.str(), allocations);
  } catch (const std::exception& e) {
    return Status::IOError("GetEmbeddedAllocationWithData 异常: " + std::string(e.what()));
  }
}

void RLMAMLTManager::BackgroundAllocationWorkerThread(DB* db) {
  WriteManagerLog("后台分配线程已启动");
  std::vector<uint32_t> cf_ids;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& p : cf_handles_) cf_ids.push_back(p.first);
  }
  std::sort(cf_ids.begin(), cf_ids.end());
  if (cf_ids.empty()) {
    WriteManagerLog("后台分配线程: 无 CF，退出");
    return;
  }
  while (true) {
    TaskCompletionData data;
    {
      std::unique_lock<std::mutex> lock(allocation_queue_mutex_);
      allocation_cv_.wait(lock, [this] {
        return stop_allocation_worker_.load() || !allocation_queue_.empty();
      });
      if (stop_allocation_worker_.load() && allocation_queue_.empty()) break;
      if (allocation_queue_.empty()) continue;
      data = std::move(allocation_queue_.front());
      allocation_queue_.pop();
    }
    InitializeManagerLogFile();
    const uint32_t tid = data.task_id;
    WriteManagerLog("[副线程] 任务 " + std::to_string(tid) + " 模型训练/推理开始 (wall clock: " +
                    FormatWallClockString() + ")");
    auto train_t0 = std::chrono::high_resolution_clock::now();
    std::unordered_map<uint32_t, double> allocations;
    Status s = GetEmbeddedAllocationWithData(cf_ids, data, &allocations);
    auto train_t1 = std::chrono::high_resolution_clock::now();
    double train_sec = std::chrono::duration<double>(train_t1 - train_t0).count();
    WriteManagerLog("[副线程] 任务 " + std::to_string(tid) + " 模型训练/推理完成 (wall clock: " +
                    FormatWallClockString() + "), 耗时: " + std::to_string(train_sec) + " 秒");
    if (!s.ok()) {
      WriteManagerLog("后台分配线程 GetEmbeddedAllocationWithData 失败: " + s.ToString());
      continue;
    }
    double total_ratio = 0.0;
    for (const auto& p : allocations) total_ratio += p.second;
    if (total_ratio > 0.0 && std::abs(total_ratio - 1.0) > 0.01) {
      WriteManagerLog("分配比例总和不为1，进行归一化...");
      for (auto& p : allocations) p.second /= total_ratio;
      for (const auto& p : allocations) {
        WriteManagerLog("归一化后 CF " + std::to_string(p.first) + " 分配比例: " +
                        std::to_string(p.second));
      }
    }
    LogEmbeddedAllocationDetails(tid, allocations);
    WriteManagerLog("[副线程] 任务 " + std::to_string(tid) + " 应用内存分配开始 (wall clock: " +
                    FormatWallClockString() + ")");
    auto apply_t0 = std::chrono::high_resolution_clock::now();
    s = ApplyAllocationsToDB(db, allocations, true);
    auto apply_t1 = std::chrono::high_resolution_clock::now();
    double apply_sec = std::chrono::duration<double>(apply_t1 - apply_t0).count();
    WriteManagerLog("[副线程] 任务 " + std::to_string(tid) + " 应用内存分配完成 (wall clock: " +
                    FormatWallClockString() + "), 耗时: " + std::to_string(apply_sec) + " 秒");
    if (!s.ok()) {
      WriteManagerLog("后台分配线程 ApplyAllocationsToDB 失败: " + s.ToString());
    }
  }
  WriteManagerLog("后台分配线程已退出");
}

void RLMAMLTManager::StartBackgroundAllocationWorker(DB* db) {
  if (!use_embedded_mode_) return;  // 仅嵌入模式使用后台分配线程
  std::lock_guard<std::mutex> lock(allocation_queue_mutex_);
  if (allocation_worker_thread_) return;
  background_db_ = db;
  stop_allocation_worker_.store(false);
  Status worker_status = StartEmbeddedPythonWorker();
  if (!worker_status.ok()) {
    WriteManagerLog("启动常驻Python worker失败，将使用单次脚本回退: " + worker_status.ToString());
  }
  allocation_worker_thread_.reset(new std::thread(&RLMAMLTManager::BackgroundAllocationWorkerThread, this, db));
  WriteManagerLog("已启动后台分配线程");
}

void RLMAMLTManager::StopBackgroundAllocationWorker() {
  {
    std::lock_guard<std::mutex> lock(allocation_queue_mutex_);
    if (!allocation_worker_thread_) return;
    stop_allocation_worker_.store(true);
    allocation_cv_.notify_all();
  }
  if (allocation_worker_thread_ && allocation_worker_thread_->joinable()) {
    allocation_worker_thread_->join();
  }
  allocation_worker_thread_.reset();
  StopEmbeddedPythonWorker();
  background_db_ = nullptr;
  WriteManagerLog("已停止后台分配线程");
}

void RLMAMLTManager::SubmitTaskCompletionData(double throughput, double latency_ms,
                                              double latency_p50_ms,
                                              double latency_p95_ms,
                                              double latency_p99_ms) {
  TaskCompletionData data;
  data.throughput = throughput;
  data.latency_ms = latency_ms;
  data.latency_p50_ms = latency_p50_ms;
  data.latency_p95_ms = latency_p95_ms;
  data.latency_p99_ms = latency_p99_ms;
  data.task_id = current_task_id_;
  data.total_ops = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& p : cf_operations_count_) {
      uint32_t cf_id = p.first;
      data.cf_operations[cf_id] = p.second;
      data.total_ops += p.second;
      auto it_ins = embedded_cf_inserts_.find(cf_id);
      data.cf_inserts[cf_id] = (it_ins != embedded_cf_inserts_.end() ? it_ins->second : 0ULL);
      auto it_upd = embedded_cf_updates_.find(cf_id);
      data.cf_updates[cf_id] = (it_upd != embedded_cf_updates_.end() ? it_upd->second : 0ULL);
    }
    for (auto& p : cf_operations_count_) p.second = 0;
    embedded_cf_inserts_.clear();
    embedded_cf_updates_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(allocation_queue_mutex_);
    allocation_queue_.push(std::move(data));
    allocation_cv_.notify_one();
  }
}

}  // namespace ROCKSDB_NAMESPACE 
