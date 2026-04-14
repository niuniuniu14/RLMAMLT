#include <iostream>
#include <string>
#include <thread>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include "rocksdb/db.h"
#include "rocksdb/options.h"
#include "rocksdb/rlmamlt.h"
#include "utilities/rlmamlt/workload_config.h"

// 这个文件声明为ROCKSDB_NAMESPACE命名空间外的函数，在utilities/rlmamlt/rlmamlt_hook.cc中实现
namespace ROCKSDB_NAMESPACE {
extern Status InitializeRLMAMLT(DB* db, const std::string& server_ip, int server_port);
extern Status ShutdownRLMAMLT();
extern Status ProcessWriteBatchWithRLMAMLT(const WriteBatch* batch, const WriteOptions& write_options);
}

using namespace ROCKSDB_NAMESPACE;

int main(int argc, char** argv) {
  // 解析命令行参数
  std::string db_path = "/tmp/rocksdb_rlmamlt_example";
  std::string server_ip = "127.0.0.1";
  int server_port = 8765;
  int num_trees = 5;
  int64_t total_ops = 10000000;
  int64_t task_size = 50000;
  
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    
    if (arg == "--db_path" && i + 1 < argc) {
      db_path = argv[++i];
    } else if (arg == "--server_ip" && i + 1 < argc) {
      server_ip = argv[++i];
    } else if (arg == "--server_port" && i + 1 < argc) {
      server_port = std::stoi(argv[++i]);
    } else if (arg == "--num_trees" && i + 1 < argc) {
      num_trees = std::stoi(argv[++i]);
    } else if (arg == "--total_ops" && i + 1 < argc) {
      total_ops = std::stoll(argv[++i]);
    } else if (arg == "--task_size" && i + 1 < argc) {
      task_size = std::stoll(argv[++i]);
    }
  }
  
  std::cout << "数据库路径: " << db_path << std::endl;
  std::cout << "RLMAMLT服务器: " << server_ip << ":" << server_port << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "每个任务的操作数: " << task_size << std::endl;
  
  // 获取工作负载配置
  WorkloadConfig workload_config = WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages << "个阶段" << std::endl;
  if (!WorkloadConfigGenerator::IsSupported(num_trees)) {
    std::cout << "警告: " << num_trees << "棵树不在预定义配置中，将使用默认均匀分布" << std::endl;
  }
  
  // 设置数据库选项
  Options options;
  options.create_if_missing = true;
  options.error_if_exists = false;
  
  // 设置总写缓冲区大小为128MB
  options.write_buffer_size = static_cast<uint64_t>(128) * 1024 * 1024;  // 128MB
  options.max_write_buffer_number = 3;
  options.min_write_buffer_number_to_merge = 1;
  //options.max_open_files = 100000;  // 限制最大打开文件数，避免"Too many open files"错误（支持40亿操作数）
  
  // 设置列族选项
  ColumnFamilyOptions cf_options;
  cf_options.write_buffer_size = static_cast<uint64_t>(32) * 1024 * 1024;  // 2MB（最小分配粒度）
  cf_options.max_write_buffer_number = 3;
  cf_options.min_write_buffer_number_to_merge = 1;
  
  // 创建列族描述符
  std::vector<ColumnFamilyDescriptor> column_families;
  column_families.push_back(ColumnFamilyDescriptor("default", cf_options));
  for (int i = 1; i < num_trees; ++i) {
    std::string cf_name = "tree_" + std::to_string(i);
    column_families.push_back(ColumnFamilyDescriptor(cf_name, cf_options));
  }
  
  // 打开数据库
  DB* db;
  std::vector<ColumnFamilyHandle*> handles;
  Status s = DB::Open(options, db_path, column_families, &handles, &db);
  
  if (!s.ok()) {
    // 如果数据库打开失败，尝试删除旧数据库并重新创建
    if (s.IsInvalidArgument()) {
      std::cout << "删除旧的数据库目录..." << std::endl;
      DestroyDB(db_path, options);
      
      // 重新创建数据库和所有列族
      s = DB::Open(options, db_path, &db);
      if (!s.ok()) {
        std::cerr << "无法创建新数据库: " << s.ToString() << std::endl;
        return 1;
      }
      
      // 创建所有列族
      for (int i = 1; i < num_trees; ++i) {
        std::string cf_name = "tree_" + std::to_string(i);
        ColumnFamilyHandle* cf_handle;
        s = db->CreateColumnFamily(ColumnFamilyOptions(), cf_name, &cf_handle);
        if (!s.ok()) {
          std::cerr << "无法创建列族 " << cf_name << ": " << s.ToString() << std::endl;
          delete db;
          return 1;
        }
        delete cf_handle;
      }
      
      // 关闭数据库
      delete db;
      
      // 重新打开数据库，这次包含所有列族
      s = DB::Open(options, db_path, column_families, &handles, &db);
    }
    
    if (!s.ok()) {
      std::cerr << "无法打开数据库: " << s.ToString() << std::endl;
      return 1;
    }
  }
  
  // 手动注册所有Column Family到RLMAMLT管理器
  auto* manager = RLMAMLTManager::GetInstance();
  bool use_embedded_with_background_worker = false;
  if (manager) {
    // 计算状态维度：1(任务操作数) + num_trees(每棵树写操作占比) + num_trees(每棵树内存分配)
    int state_dim = 2 * num_trees + 1;
    // 动作维度等于列族数量
    int action_dim = num_trees;
    
    // 使用嵌入模式（无需socket通信，大幅提升性能）
    Status init_status = manager->InitializeEmbedded(state_dim, action_dim);
    if (!init_status.ok()) {
      std::cerr << "初始化嵌入模式失败: " << init_status.ToString() << std::endl;
      std::cerr << "将使用socket模式..." << std::endl;
      // 回退到socket模式
      manager->Initialize("127.0.0.1", 8765);
      // socket模式需要初始化RLMAMLT系统
      s = InitializeRLMAMLT(db, server_ip, server_port);
      if (!s.ok()) {
        std::cerr << "无法初始化RLMAMLT系统: " << s.ToString() << std::endl;
        // 清理
        for (auto* handle : handles) {
          delete handle;
        }
        delete db;
        return 1;
      }
    } else {
      std::cout << "已启用嵌入模式（无需Python服务器）" << std::endl;
      use_embedded_with_background_worker = true;
    }
    
    // 注册default列族
    manager->RegisterColumnFamily(0, db->DefaultColumnFamily());
    
    // 注册其他列族
    for (size_t i = 0; i < handles.size(); ++i) {
      manager->RegisterColumnFamily(handles[i]->GetID(), handles[i]);
      std::cout << "注册Column Family: ID=" << handles[i]->GetID() 
                << ", Name=" << handles[i]->GetName() << std::endl;
    }
    
    if (use_embedded_with_background_worker) {
      // 嵌入模式：启动后台分配线程（模型训练+应用内存分配与主线程并行，主线程仅做数据库写入）
      manager->StartBackgroundAllocationWorker(db);
      std::cout << "已启动后台分配线程（与写入并行）" << std::endl;
      // 首次分配（阻塞一次），后续任务由后台线程异步更新
      Status init_alloc = manager->UpdateMemoryAllocation(db);
      if (!init_alloc.ok()) {
        std::cout << "初始内存分配失败（继续执行）: " << init_alloc.ToString() << std::endl;
      }
    } else {
      manager->StartPerformanceMonitoring(db);
      std::cout << "已启动性能监控线程（socket模式）" << std::endl;
    }
  }
  
  // 生成随机工作负载
  int64_t ops_completed = 0;
  int64_t task_ops = 0;
  int task_id = 0;
  int current_stage = 0;
  int64_t stage_size = total_ops / 10;  // 每个阶段的操作数
  int64_t num_tasks = total_ops / task_size;  // 计算总任务数
  
  // 限制keys_per_cf的内存增长：每个CF最多保留10000个key（FIFO策略）
  // 这样可以避免在40亿操作数时内存无限增长
  //static constexpr size_t MAX_KEYS_PER_CF = 10000;
  
  auto start_time = std::chrono::high_resolution_clock::now();
  
  // 定义10个阶段的insert/update比例：所有阶段都是50%-50%的insert和update操作
  std::vector<std::pair<double, double>> stage_ratios = {
    {0.5, 0.5},  // 阶段0: 50% insert, 50% update
    {0.5, 0.5},  // 阶段1: 50% insert, 50% update
    {0.5, 0.5},  // 阶段2: 50% insert, 50% update
    {0.5, 0.5},  // 阶段3: 50% insert, 50% update
    {0.5, 0.5},  // 阶段4: 50% insert, 50% update
    {0.5, 0.5},  // 阶段5: 50% insert, 50% update
    {0.5, 0.5},  // 阶段6: 50% insert, 50% update
    {0.5, 0.5},  // 阶段7: 50% insert, 50% update
    {0.5, 0.5},  // 阶段8: 50% insert, 50% update
    {0.5, 0.5}   // 阶段9: 50% insert, 50% update
  };
  
  // 用于记录每个CF的key
  std::vector<std::vector<std::string>> keys_per_cf(num_trees);
  
  // 工作负载变化检测相关变量
  struct WorkloadState {
    double last_throughput = 0.0;
    double last_latency = 0.0;
    int stable_operations = 0;  // 稳定操作计数
    int current_stage = 0;
    std::vector<double> cf_operation_ratios;  // 各CF的操作比例
    std::chrono::high_resolution_clock::time_point last_change_time;
    
    WorkloadState(int num_trees) : cf_operation_ratios(num_trees, 1.0 / num_trees) {
      last_change_time = std::chrono::high_resolution_clock::now();
    }
  };
  
  WorkloadState workload_state(num_trees);
  
  // 智能工作负载变化检测函数
  auto detect_workload_change = [&workload_state, &ops_completed, total_ops, num_trees](
      double current_throughput, double current_latency, 
      const std::vector<int64_t>& cf_operation_counts) -> bool {
    
    auto now = std::chrono::high_resolution_clock::now();
    auto time_since_last_change = std::chrono::duration_cast<std::chrono::seconds>(
        now - workload_state.last_change_time).count();
    
    // 计算各CF的操作比例
    int64_t total_cf_ops = 0;
    for (int64_t count : cf_operation_counts) {
      total_cf_ops += count;
    }
    
    std::vector<double> current_cf_ratios(num_trees);
    for (int i = 0; i < num_trees; ++i) {
      current_cf_ratios[i] = total_cf_ops > 0 ? 
          static_cast<double>(cf_operation_counts[i]) / static_cast<double>(total_cf_ops) : 1.0 / num_trees;
    }
    
    // 检测性能变化
    double throughput_change = std::abs(current_throughput - workload_state.last_throughput) / 
                              (workload_state.last_throughput > 0 ? workload_state.last_throughput : 1.0);
    double latency_change = std::abs(current_latency - workload_state.last_latency) / 
                           (workload_state.last_latency > 0 ? workload_state.last_latency : 1.0);
    
    // 检测CF分布变化
    double cf_distribution_change = 0.0;
    for (int i = 0; i < num_trees; ++i) {
      cf_distribution_change += std::abs(current_cf_ratios[i] - workload_state.cf_operation_ratios[i]);
    }
    
    // 变化检测条件 - 更敏感的设置
    bool performance_changed = (throughput_change > 0.15 || latency_change > 0.15);  // 15%变化
    bool distribution_changed = (cf_distribution_change > 0.25);  // 25%分布变化
    bool time_elapsed = (time_since_last_change > 20);  // 20秒间隔
    bool operation_threshold = (ops_completed % (total_ops / 50) == 0);  // 每2%操作检查一次
    
    // 阶段边界检测 - 在关键阶段边界强制触发变化
    double progress = static_cast<double>(ops_completed) / static_cast<double>(total_ops);
    bool stage_boundary = (progress >= 0.3 && progress < 0.31) || 
                         (progress >= 0.7 && progress < 0.71);
    
    bool should_change = (performance_changed || distribution_changed || stage_boundary) && 
                        (time_elapsed || operation_threshold);
    
    if (should_change) {
      double current_progress = static_cast<double>(ops_completed) / total_ops;
      std::cout << "=== 检测到工作负载变化 ===" << std::endl;
      std::cout << "  当前进度: " << (current_progress * 100) << "%" << std::endl;
      std::cout << "  吞吐量变化: " << (throughput_change * 100) << "%" << std::endl;
      std::cout << "  延迟变化: " << (latency_change * 100) << "%" << std::endl;
      std::cout << "  CF分布变化: " << (cf_distribution_change * 100) << "%" << std::endl;
      
      // 输出当前CF分布
      std::cout << "  当前CF分布: [";
      for (int i = 0; i < num_trees; ++i) {
        std::cout << "CF" << i << ":" << (current_cf_ratios[i] * 100) << "%";
        if (i < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      
      // 更新状态
      workload_state.last_throughput = current_throughput;
      workload_state.last_latency = current_latency;
      workload_state.cf_operation_ratios = current_cf_ratios;
      workload_state.last_change_time = now;
      workload_state.stable_operations = 0;
      
      return true;
    }
    
    workload_state.stable_operations++;
    return false;
  };
  
  // 自适应CF分布生成函数（使用统一配置）
  auto get_adaptive_cf_distribution = [&workload_config, &ops_completed, total_ops]() -> std::vector<double> {
    double progress = static_cast<double>(ops_completed) / static_cast<double>(total_ops);
    
    // 阶段切换检测和日志输出
    static int last_stage = -1;
    int workload_stage = workload_config.GetCurrentStage(progress);
    
    if (workload_stage != last_stage && workload_stage >= 0 && 
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      std::cout << "  目标分布: [";
      for (size_t i = 0; i < workload_config.stages[workload_stage].cf_ratios.size(); ++i) {
        std::cout << "CF" << i << ":" << (workload_config.stages[workload_stage].cf_ratios[i] * 100) << "%";
        if (i < workload_config.stages[workload_stage].cf_ratios.size() - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      last_stage = workload_stage;
    }
    
    // 返回当前阶段的分布
    return workload_config.GetDistribution(progress);
  };
  
  // 创建性能指标输出文件
  std::string output_dir = "performance_logs";
  // 创建目录（如果不存在）
  #ifdef _WIN32
    _mkdir(output_dir.c_str());
  #else
    mkdir(output_dir.c_str(), 0755);
  #endif
  
  // 生成文件名：方案名_时间戳.txt
  auto file_now = std::chrono::system_clock::now();
  auto file_time_t = std::chrono::system_clock::to_time_t(file_now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/rlmamlt_" 
              << std::put_time(std::localtime(&file_time_t), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();
  
  std::ofstream metrics_out(metrics_file);
  if (!metrics_out.is_open()) {
    std::cerr << "警告: 无法创建性能指标文件: " << metrics_file << std::endl;
  } else {
    // 写入文件头信息
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: rlmamlt" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << num_tasks << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布" << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }
  
  std::cout << "开始生成工作负载..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;
  
  // 用于计算平均性能的变量
  int batch_size = 10;  // 每10个任务计算一次平均
  double batch_total_throughput = 0.0;
  double batch_total_latency = 0.0;
  int batch_count = 0;
  
  // 执行工作负载
  for (int64_t i = 0; i < num_tasks; ++i) {
    // 更新任务ID
    auto* task_manager = RLMAMLTManager::GetInstance();
    if (task_manager) {
      Status task_id_status = task_manager->UpdateTaskId(i + 1);
      if (!task_id_status.ok()) {
        std::cout << "更新任务ID失败: " << task_id_status.ToString() << std::endl;
      }
      if (use_embedded_with_background_worker) {
        task_manager->LogEmbeddedMainThreadWriteStart(static_cast<uint32_t>(i + 1));
      }
    }
    
    // 任务开始时间
    auto task_start_time = std::chrono::high_resolution_clock::now();
    task_ops = 0;
    
    // 记录各CF的操作计数
    std::vector<int64_t> cf_operation_counts(num_trees, 0);
    
    // 执行任务
    double total_latency = 0.0;  // 累计延迟
    int measured_ops = 0;        // 已测量的操作数
    
    for (int64_t j = 0; j < task_size; ++j) {
      // 更新当前阶段
      current_stage = static_cast<int>(ops_completed / stage_size);
      if (current_stage >= 10) current_stage = 9;
      
      // 获取当前阶段的insert/update比例
      double insert_ratio = stage_ratios[current_stage].first;
      double update_ratio = stage_ratios[current_stage].second;
      
      // 获取自适应CF分布
      std::vector<double> cf_distribution = get_adaptive_cf_distribution();
      
      // 选择Column Family
      double random_val = static_cast<double>(rand()) / RAND_MAX;
      double cumulative = 0.0;
      int cf_idx = 0;
      
      for (int k = 0; k < num_trees; ++k) {
        cumulative += cf_distribution[k];
        if (random_val < cumulative) {
          cf_idx = k;
          break;
        }
      }
      
      ColumnFamilyHandle* cf_handle = (cf_idx == 0) ? db->DefaultColumnFamily() : handles[cf_idx - 1];
      
      // 生成key
      std::string cf_name = (cf_idx == 0) ? "default" : "tree_" + std::to_string(cf_idx);
      std::string key;
      
      // 决定操作类型
      bool is_update = (rand() / static_cast<double>(RAND_MAX)) < update_ratio && !keys_per_cf[cf_idx].empty();
      
      if (is_update && !keys_per_cf[cf_idx].empty()) {
        // 执行UPDATE操作
        int key_idx = rand() % keys_per_cf[cf_idx].size();
        key = keys_per_cf[cf_idx][key_idx];
        
        // 生成value
        std::string value(100, 'v');
        for (int l = 0; l < 100; ++l) {
          value[l] = 'a' + (rand() % 26);
        }
        
        // 写入数据库（每10个操作测量一次延迟，提高采样频率以更准确反映延迟信息）
        if (j % 10 == 0) {
          auto op_start = std::chrono::high_resolution_clock::now();
          s = db->Put(WriteOptions(), cf_handle, key, value);
          auto op_end = std::chrono::high_resolution_clock::now();
          
          // 计算单个操作的延迟（微秒）
          auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
              op_end - op_start).count();
          total_latency += op_duration;
          measured_ops++;
        } else {
          s = db->Put(WriteOptions(), cf_handle, key, value);
        }
        
        // 移除频繁的操作报告以提高性能
        // WriteBatch batch;
        // batch.Put(cf_handle, key, value);
        // ProcessWriteBatchWithRLMAMLT(&batch, WriteOptions());
      } else {
        // 执行INSERT操作
        key = cf_name + ":key:" + std::to_string(rand() % 1000000000);
        keys_per_cf[cf_idx].push_back(key);
        
        // FIFO策略：限制每个CF最多保留MAX_KEYS_PER_CF个key，避免内存无限增长
//        if (keys_per_cf[cf_idx].size() > MAX_KEYS_PER_CF) {
//          keys_per_cf[cf_idx].erase(keys_per_cf[cf_idx].begin());
//        }
        
        // 生成value
        std::string value(100, 'v');
        for (int l = 0; l < 100; ++l) {
          value[l] = 'a' + (rand() % 26);
        }
        
        // 写入数据库（每10个操作测量一次延迟，提高采样频率以更准确反映延迟信息）
        if (j % 10 == 0) {
          auto op_start = std::chrono::high_resolution_clock::now();
          s = db->Put(WriteOptions(), cf_handle, key, value);
          auto op_end = std::chrono::high_resolution_clock::now();
          
          // 计算单个操作的延迟（微秒）
          auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
              op_end - op_start).count();
          total_latency += op_duration;
          measured_ops++;
        } else {
          s = db->Put(WriteOptions(), cf_handle, key, value);
        }
        
        // 移除频繁的操作报告以提高性能
        // WriteBatch batch;
        // batch.Put(cf_handle, key, value);
        // ProcessWriteBatchWithRLMAMLT(&batch, WriteOptions());
      }
      
      if (!s.ok()) {
        std::cerr << "写入失败: " << s.ToString() << std::endl;
        break;
      }
      
      // 报告操作类型
      if (task_manager) {
        std::string operation_type = is_update ? "update" : "insert";
        task_manager->ReportOperation(operation_type, cf_idx);
      }
      
      // 更新操作计数
      cf_operation_counts[cf_idx]++;
      ops_completed++;
      task_ops++;
      
      // 打印进度
      if (ops_completed % 1000000 == 0) {
        std::cout << "已完成 " << ops_completed << "/" << total_ops << " 操作" << std::endl;
      }
    }
    
    // 计算任务性能指标
    auto task_end_time = std::chrono::high_resolution_clock::now();
    auto task_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        task_end_time - task_start_time).count() / 1000.0;
    double task_throughput = task_ops / task_duration;
    
    // 计算真实的平均操作延迟（基于采样测量），保留更高精度
    double task_latency_us = (measured_ops > 0) ? (total_latency / measured_ops) : 0.0;
    double task_latency_ms = task_latency_us / 1000.0;
    
    // 获取当前CF分布用于写入文件
    std::vector<double> current_cf_distribution = get_adaptive_cf_distribution();
    
    // 写入性能指标到文件
    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed << std::setprecision(2) << task_latency_us 
                  << " | " << measured_ops << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (current_cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]" << std::endl;
      metrics_out.flush();  // 确保立即写入
    }
    
    // 累计用于计算平均性能
    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;  // 使用毫秒单位进行累计
    batch_count++;
    
    // 输出采样信息（每10个任务输出一次）
    if ((i + 1) % 10 == 0) {
      // 计算平均性能
      double avg_throughput = batch_total_throughput / batch_count;
      double avg_latency = batch_total_latency / batch_count;
      
      std::cout << "任务 " << (i + 1) << " 延迟采样: 测量了 " << measured_ops 
                << "/" << task_ops << " 个操作, 平均延迟=" << std::fixed << std::setprecision(4) << task_latency_ms 
                << " ms (" << std::setprecision(2) << task_latency_us << " us)" << std::endl;
      std::cout << "  吞吐量=" << task_throughput << " ops/s" << std::endl;
      
      // 输出批次平均性能
      std::cout << "  批次平均性能 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1) 
                << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << avg_latency << " ms" << std::endl;
      
      // 写入批次平均性能到文件
      if (metrics_out.is_open()) {
        metrics_out << "# 批次平均 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1) 
                    << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(2) << (avg_latency * 1000.0) << " us" << std::endl;
        metrics_out.flush();
      }
      
      // 重置批次统计
      batch_total_throughput = 0.0;
      batch_total_latency = 0.0;
      batch_count = 0;
    }
    
    // 检测工作负载变化
    bool workload_changed = detect_workload_change(task_throughput, task_latency_ms, cf_operation_counts);
    
    if (workload_changed) {
      std::cout << "任务 " << (i + 1) << " 检测到工作负载变化，触发内存重新分配" << std::endl;
    }
    
    // 任务完成
    if (task_manager) {
      try {
        task_manager->ReportLatency(task_latency_ms);
        if (use_embedded_with_background_worker) {
          task_manager->LogEmbeddedMainThreadWriteEnd(static_cast<uint32_t>(i + 1), task_duration);
          // 嵌入模式：仅提交数据给后台线程（低延迟），主线程不阻塞
          task_manager->SubmitTaskCompletionData(task_throughput, task_latency_ms);
        } else {
          task_manager->NotifyTaskComplete();
          Status alloc_status = task_manager->UpdateMemoryAllocation(db);
          if (!alloc_status.ok()) {
            std::cout << "内存分配更新失败（继续执行）: " << alloc_status.ToString() << std::endl;
          }
        }
      } catch (const std::exception& e) {
        std::cerr << "通知RLMAMLT管理器失败: " << e.what() << std::endl;
      }
    }
  }
  
  auto end_time = std::chrono::high_resolution_clock::now();
  auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count() / 1000.0;
  
  double total_throughput = ops_completed / total_duration;
  
  std::cout << "所有操作完成." << std::endl;
  std::cout << "总操作数: " << ops_completed << std::endl;
  std::cout << "总时间: " << total_duration << " 秒" << std::endl;
  std::cout << "总吞吐量: " << total_throughput << " ops/s" << std::endl;
  
  // 嵌入模式：停止后台分配线程并等待队列中的任务处理完毕
  if (manager && use_embedded_with_background_worker) {
    manager->StopBackgroundAllocationWorker();
  }
  
  // 写入最终统计到文件
  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << total_throughput << " ops/s" << std::endl;
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }
  
  // 关闭RLMAMLT系统
  s = ShutdownRLMAMLT();
  if (!s.ok()) {
    std::cerr << "关闭RLMAMLT系统失败: " << s.ToString() << std::endl;
  }
  
  // 清理
  for (auto* handle : handles) {
    db->DropColumnFamily(handle);
    delete handle;
  }
  
  delete db;
  
  return 0;
} 
