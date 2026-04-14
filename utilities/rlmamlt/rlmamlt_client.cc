#include "rocksdb/rlmamlt.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstring>
#include <iostream>
#include <sstream>
#include <fstream>
#include <chrono>
#include <iomanip>

#include "rocksdb/status.h"
#include "util/coding.h"
#include "util/string_util.h"

namespace ROCKSDB_NAMESPACE {

// 全局日志文件流
static std::ofstream log_file;
static std::mutex log_mutex;

// 初始化日志文件
void InitializeLogFile() {
  std::lock_guard<std::mutex> lock(log_mutex);
  if (!log_file.is_open()) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << "/tmp/rlmamlt_client_" << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S") << ".log";
    log_file.open(ss.str(), std::ios::app);
  }
}

// 写入日志文件
void WriteLog(const std::string& message) {
  std::lock_guard<std::mutex> lock(log_mutex);
  if (log_file.is_open()) {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    log_file << "[" << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << "] " << message << std::endl;
    log_file.flush();
  }
}

namespace {
// 简单的JSON生成和解析函数
std::string CreateJsonMessage(const std::string& message_type,
                             const std::unordered_map<std::string, std::string>& fields) {
  std::ostringstream json;
  json << "{\"type\":\"" << message_type << "\"";
  
  for (const auto& field : fields) {
    json << ",\"" << field.first << "\":\"" << field.second << "\"";
  }
  
  json << "}";
  return json.str();
}

Status ParseJsonResponse(const std::string& json, std::unordered_map<std::string, std::string>* fields) {
  std::string json_copy = json;
  // 去除首尾大括号
  if (json_copy.size() >= 2 && json_copy[0] == '{' && json_copy[json_copy.size() - 1] == '}') {
    json_copy = json_copy.substr(1, json_copy.size() - 2);
  } else {
    return Status::InvalidArgument("Invalid JSON");
  }
  
  // 改进的JSON解析逻辑，正确处理包含逗号的字符串值
  size_t pos = 0;
  while (pos < json_copy.length()) {
    // 跳过空白字符
    while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
      pos++;
    }
    if (pos >= json_copy.length()) break;
    
    // 查找键
    if (json_copy[pos] != '"') {
      // 如果不是以引号开头，跳过到下一个逗号
      while (pos < json_copy.length() && json_copy[pos] != ',') {
        pos++;
      }
      if (pos < json_copy.length()) pos++; // 跳过逗号
      continue;
    }
    
    // 提取键（假设键总是被引号包围）
    size_t key_start = pos + 1;
    size_t key_end = json_copy.find('"', key_start);
    if (key_end == std::string::npos) break;
    
    std::string key = json_copy.substr(key_start, key_end - key_start);
    pos = key_end + 1;
    
    // 跳过空白字符和冒号
    while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
      pos++;
    }
    if (pos >= json_copy.length() || json_copy[pos] != ':') break;
    pos++; // 跳过冒号
    
    // 跳过空白字符
    while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
      pos++;
    }
    if (pos >= json_copy.length()) break;
    
    // 提取值
    std::string value;
    if (json_copy[pos] == '"') {
      // 字符串值
      size_t value_start = pos + 1;
      size_t value_end = value_start;
      
      // 查找字符串结束引号，处理转义字符
      while (value_end < json_copy.length()) {
        if (json_copy[value_end] == '"' && (value_end == value_start || json_copy[value_end - 1] != '\\')) {
          break;
        }
        value_end++;
      }
      
      if (value_end < json_copy.length()) {
        value = json_copy.substr(value_start, value_end - value_start);
        pos = value_end + 1;
      } else {
        break;
      }
    } else {
      // 非字符串值（数字、布尔值等）
      size_t value_start = pos;
      while (pos < json_copy.length() && json_copy[pos] != ',' && json_copy[pos] != '}') {
        pos++;
      }
      value = json_copy.substr(value_start, pos - value_start);
      
      // 去除尾部空白字符
      while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
        value.pop_back();
      }
    }
    
    (*fields)[key] = value;
    
    // 跳过逗号
    while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
      pos++;
    }
    if (pos < json_copy.length() && json_copy[pos] == ',') {
      pos++;
    }
  }
  
  // 检查是否成功
  auto it = fields->find("status");
  if (it != fields->end()) {
    if (it->second != "success") {
      auto error_it = fields->find("message");
      if (error_it != fields->end()) {
        return Status::InvalidArgument("RLMAMLT服务器错误: " + error_it->second);
      }
      return Status::InvalidArgument("RLMAMLT服务器未知错误");
    }
  }
  
  return Status::OK();
}

}  // namespace

RLMAMLTClient::RLMAMLTClient(const std::string& server_ip, int server_port)
    : server_ip_(server_ip),
      server_port_(server_port),
      socket_fd_(-1),
      connected_(false) {}

RLMAMLTClient::~RLMAMLTClient() {
  Close();
}

Status RLMAMLTClient::Connect() {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (connected_) {
    return Status::OK();
  }
  
  // 创建socket
  socket_fd_ = socket(AF_INET, SOCK_STREAM, 0);
  if (socket_fd_ < 0) {
    return Status::IOError("无法创建socket");
  }
  
  // 配置服务器地址
  struct sockaddr_in server_addr;
  memset(&server_addr, 0, sizeof(server_addr));
  server_addr.sin_family = AF_INET;
  server_addr.sin_port = htons(server_port_);
  
  if (inet_pton(AF_INET, server_ip_.c_str(), &server_addr.sin_addr) <= 0) {
    close(socket_fd_);
    socket_fd_ = -1;
    return Status::InvalidArgument("无效的服务器IP地址");
  }
  
  // 设置连接超时
  struct timeval tv;
  tv.tv_sec = 2;  // 2秒超时（从10秒减少）
  tv.tv_usec = 0;
  setsockopt(socket_fd_, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof tv);
  setsockopt(socket_fd_, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv, sizeof tv);
  
  // 连接服务器
  if (connect(socket_fd_, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
    close(socket_fd_);
    socket_fd_ = -1;
    return Status::IOError("无法连接到RLMAMLT服务器");
  }
  
  connected_ = true;
  return Status::OK();
}

void RLMAMLTClient::Close() {
  std::lock_guard<std::mutex> lock(mutex_);
  
  if (socket_fd_ >= 0) {
    close(socket_fd_);
    socket_fd_ = -1;
  }
  
  connected_ = false;
}

Status RLMAMLTClient::SendRequest(const std::string& request, std::string* response) {
  if (!connected_) {
    return Status::IOError("未连接到RLMAMLT服务器");
  }
  
  try {
    // 初始化日志文件
    InitializeLogFile();
    
    // 发送请求
    ssize_t total_sent = 0;
    ssize_t bytes_left = request.size();
    ssize_t bytes_sent;
    
    WriteLog("发送请求: " + request);
    
    while (total_sent < static_cast<ssize_t>(request.size())) {
      bytes_sent = send(socket_fd_, request.c_str() + total_sent, bytes_left, 0);
      if (bytes_sent < 0) {
        std::cerr << "发送请求失败: " << strerror(errno) << std::endl;
        return Status::IOError("发送请求失败");
      }
      total_sent += bytes_sent;
      bytes_left -= bytes_sent;
    }
    
    // 接收响应
    char buffer[4096];
    ssize_t bytes_received;
    response->clear();
    
    struct timeval tv;
    tv.tv_sec = 2;  // 2秒超时（从30秒减少）
    tv.tv_usec = 0;
    
    fd_set read_fds;
    FD_ZERO(&read_fds);
    FD_SET(socket_fd_, &read_fds);
    
    WriteLog("等待服务器响应...");
    
    // 等待响应
    int select_result = select(socket_fd_ + 1, &read_fds, NULL, NULL, &tv);
    
    if (select_result < 0) {
      std::cerr << "等待响应时出错: " << strerror(errno) << std::endl;
      return Status::IOError("等待响应时出错");
    } else if (select_result == 0) {
      std::cerr << "等待响应超时（2秒）" << std::endl;
      return Status::TimedOut("等待响应超时");
    }
    
    WriteLog("开始接收响应...");

    bytes_received = recv(socket_fd_, buffer, sizeof(buffer) - 1, 0);
    if (bytes_received <= 0) {
      std::cerr << "接收响应失败: " << strerror(errno) << std::endl;
      return Status::IOError("接收响应失败");
    }
    
    buffer[bytes_received] = '\0';
    response->append(buffer);
    
    WriteLog("收到服务器响应: " + *response);
    return Status::OK();
  } catch (const std::exception& e) {
    std::cerr << "发送请求时发生异常: " << e.what() << std::endl;
    return Status::IOError("发送请求时发生异常");
  }
}

Status RLMAMLTClient::ReportOperation(const std::string& operation_type, uint32_t cf_id) {
  if (!connected_) {
    Status s = Connect();
    if (!s.ok()) {
      return s;
    }
  }
  
  std::unordered_map<std::string, std::string> fields;
  fields["operation_type"] = operation_type;
  fields["cf_id"] = std::to_string(cf_id);
  
  std::string request = CreateJsonMessage("operation_report", fields);
  std::string response;
  
  Status s = SendRequest(request, &response);
  if (!s.ok()) {
    return s;
  }
  
  std::unordered_map<std::string, std::string> result;
  return ParseJsonResponse(response, &result);
}

Status RLMAMLTClient::ReportTreeStats(uint32_t cf_id, size_t mem_usage, size_t write_buffer_size) {
  if (!connected_) {
    Status s = Connect();
    if (!s.ok()) {
      return s;
    }
  }
  
  std::unordered_map<std::string, std::string> fields;
  fields["cf_id"] = std::to_string(cf_id);
  fields["mem_usage"] = std::to_string(mem_usage);
  fields["write_buffer_size"] = std::to_string(write_buffer_size);
  
  std::string request = CreateJsonMessage("lsm_tree_stats", fields);
  std::string response;
  
  Status s = SendRequest(request, &response);
  if (!s.ok()) {
    return s;
  }
  
  std::unordered_map<std::string, std::string> result;
  return ParseJsonResponse(response, &result);
}

Status RLMAMLTClient::ReportPerformanceMetrics(double throughput, double latency) {
  if (!connected_) {
    return Status::InvalidArgument("未连接到RLMAMLT服务器");
  }

  try {
    // 构建性能指标消息
    std::unordered_map<std::string, std::string> fields;
    fields["throughput"] = std::to_string(throughput);
    fields["latency"] = std::to_string(latency);
    
    std::string request = CreateJsonMessage("performance_metrics", fields);
    std::string response;
    
    Status s = SendRequest(request, &response);
    if (!s.ok()) {
      std::cerr << "发送性能指标失败: " << s.ToString() << std::endl;
      return s;
    }
    
    std::unordered_map<std::string, std::string> result;
    return ParseJsonResponse(response, &result);
  } catch (const std::exception& e) {
    std::cerr << "报告性能指标时发生异常: " << e.what() << std::endl;
    return Status::IOError("报告性能指标时发生异常");
  }
}

Status RLMAMLTClient::UpdateTaskId(uint32_t task_id) {
  if (!connected_) {
    return Status::InvalidArgument("未连接到RLMAMLT服务器");
  }

  try {
    // 构建任务ID更新消息
    std::unordered_map<std::string, std::string> fields;
    fields["task_id"] = std::to_string(task_id);
    
    std::string request = CreateJsonMessage("update_task_id", fields);
    std::string response;
    
    Status s = SendRequest(request, &response);
    if (!s.ok()) {
      std::cerr << "发送任务ID更新失败: " << s.ToString() << std::endl;
      return s;
    }
    
    std::unordered_map<std::string, std::string> result;
    return ParseJsonResponse(response, &result);
  } catch (const std::exception& e) {
    std::cerr << "更新任务ID时发生异常: " << e.what() << std::endl;
    return Status::IOError("更新任务ID时发生异常");
  }
}

Status RLMAMLTClient::GetMemoryAllocation(
    const std::vector<uint32_t>& cf_ids,
    std::unordered_map<uint32_t, double>* allocations) {
  if (!connected_) {
    return Status::InvalidArgument("未连接到RLMAMLT服务器");
  }

  try {
    // 构建内存分配请求消息
    std::unordered_map<std::string, std::string> fields;
    fields["num_cfs"] = std::to_string(cf_ids.size());
    
    std::string cf_ids_str = "[";
    for (size_t i = 0; i < cf_ids.size(); ++i) {
      if (i > 0) {
        cf_ids_str += ",";
      }
      cf_ids_str += std::to_string(cf_ids[i]);
    }
    cf_ids_str += "]";
    fields["cf_ids"] = cf_ids_str;
    
    std::string request = CreateJsonMessage("get_memory_allocation", fields);
    std::string response;
    
    Status s = SendRequest(request, &response);
    if (!s.ok()) {
      std::cerr << "发送内存分配请求失败: " << s.ToString() << std::endl;
      return s;
    }
    
    std::unordered_map<std::string, std::string> result;
    s = ParseJsonResponse(response, &result);
    if (!s.ok()) {
      return s;
    }
    
    // 解析内存分配结果
    auto it = result.find("allocations");
    if (it != result.end()) {
      std::string allocations_str = it->second;
      // 去除首尾方括号
      if (allocations_str.size() >= 2 && 
          allocations_str[0] == '[' && 
          allocations_str[allocations_str.size() - 1] == ']') {
        allocations_str = allocations_str.substr(1, allocations_str.size() - 2);
      }
      
      // 解析每个分配
      std::vector<std::string> parts = StringSplit(allocations_str, ',');
      for (const auto& part : parts) {
        size_t colon_pos = part.find(':');
        if (colon_pos != std::string::npos) {
          uint32_t cf_id = std::stoul(part.substr(0, colon_pos));
          double ratio = std::stod(part.substr(colon_pos + 1));
          (*allocations)[cf_id] = ratio;
        }
      }
    }
    
    return Status::OK();
  } catch (const std::exception& e) {
    std::cerr << "获取内存分配时发生异常: " << e.what() << std::endl;
    return Status::IOError("获取内存分配时发生异常");
  }
}

}  // namespace ROCKSDB_NAMESPACE 
