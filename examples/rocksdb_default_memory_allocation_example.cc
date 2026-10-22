#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <thread>
#include <cstdlib>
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
#include "utilities/rlmamlt/workload_config.h"
#include "utilities/rlmamlt/preload_workload.h"

// RocksDB默认内存分配方案：每棵LSM树固定2MB写内存
class RocksdbDefaultMemoryAllocation {
private:
  static constexpr size_t FIXED_MEMORY_PER_CF = 2 * 1024 * 1024; // 2MB per CF
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  int num_column_families_;
  
public:
  RocksdbDefaultMemoryAllocation(int num_cfs) : num_column_families_(num_cfs) {
    // 为每个Column Family设置相同的固定内存配置
    for (int i = 0; i < num_cfs; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      
      // 设置固定的写缓冲区大小
      cf_opt.write_buffer_size = FIXED_MEMORY_PER_CF;
      cf_opt.max_write_buffer_number = 3;  // 最多3个写缓冲区
      cf_opt.min_write_buffer_number_to_merge = 1;
      
      // 设置其他相关参数
      // target_file_size_base 等于 write_buffer_size
      cf_opt.target_file_size_base = FIXED_MEMORY_PER_CF;
      // max_bytes_for_level_base 等于 8 * target_file_size_base
      cf_opt.max_bytes_for_level_base = FIXED_MEMORY_PER_CF * 8;
      cf_opt.level0_file_num_compaction_trigger = 4;
      cf_opt.level0_slowdown_writes_trigger = 20;
      cf_opt.level0_stop_writes_trigger = 36;
      
      // 压缩选项
      cf_opt.compression = rocksdb::kNoCompression;  // 使用无压缩避免依赖问题
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      cf_opt.level_compaction_dynamic_level_bytes = false;
      
      cf_options_.push_back(cf_opt);
    }
  }
  
  // 获取Column Family选项
  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int cf_index) const {
    return cf_options_[cf_index];
  }
  
  // 获取内存分配信息
  std::string GetMemoryAllocationInfo() const {
    std::string info = "RocksDB默认内存分配方案:\n";
    info += "  每棵LSM树固定内存: " + std::to_string(FIXED_MEMORY_PER_CF / (1024*1024)) + "MB\n";
    info += "  总内存分配: " + std::to_string((FIXED_MEMORY_PER_CF * num_column_families_) / (1024*1024)) + "MB\n";
    info += "  分配策略: 固定均匀分配\n";
    return info;
  }
  
  // 获取当前内存分配（用于对比）
  std::vector<double> GetCurrentAllocation() const {
    std::vector<double> allocation(num_column_families_, 1.0 / num_column_families_);
    return allocation;
  }
};

// 工作负载生成器
class WorkloadGenerator {
private:
  int num_trees_;
  static constexpr size_t MAX_KEYS_PER_CF = 1000000;
  std::vector<std::vector<std::string>> keys_per_cf_;
  std::mt19937 rng_;
  
public:
public:
  std::vector<std::vector<std::string>>& MutableKeysPerCf() { return keys_per_cf_; }
  std::mt19937& MutableRng() { return rng_; }
  static constexpr size_t GetMaxKeysPerCf() { return MAX_KEYS_PER_CF; }

  WorkloadGenerator(int num_trees) : num_trees_(num_trees), rng_(std::random_device{}()) {
    keys_per_cf_.resize(num_trees);
  }
  
  // 生成自适应CF分布（使用统一配置）
  std::vector<double> GetAdaptiveCFDistribution(int64_t ops_completed, int64_t total_ops,
                                                 const ROCKSDB_NAMESPACE::WorkloadConfig& config) {
    double progress = static_cast<double>(ops_completed) / total_ops;
    return config.GetDistribution(progress);
  }
  
  // 执行数据库操作
  rocksdb::Status ExecuteOperation(rocksdb::DB* db, 
                                 const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
                                 const std::vector<double>& cf_distribution,
                                 double update_ratio) {
    // 选择Column Family
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double random_val = dist(rng_);
    double cumulative = 0.0;
    int cf_idx = 0;
    
    for (int i = 0; i < num_trees_; ++i) {
      cumulative += cf_distribution[i];
      if (random_val < cumulative) {
        cf_idx = i;
        break;
      }
    }
    
    rocksdb::ColumnFamilyHandle* cf_handle = handles[cf_idx];

    // 决定操作类型
    bool is_update = (dist(rng_) < update_ratio) && !keys_per_cf_[cf_idx].empty();

    std::string key, value;
    if (is_update) {
      // UPDATE操作
      std::uniform_int_distribution<int> key_dist(0, keys_per_cf_[cf_idx].size() - 1);
      key = keys_per_cf_[cf_idx][key_dist(rng_)];
    } else {
      // INSERT操作
      std::string base = "tree_" + std::to_string(cf_idx) + ":key:" + std::to_string(rng_() % 1000000000);
      if (base.size() < 128) base.resize(128, '0');
      else if (base.size() > 128) base.resize(128);
      key = base;
      if (keys_per_cf_[cf_idx].size() < MAX_KEYS_PER_CF) {
        keys_per_cf_[cf_idx].push_back(key);
      } else {
        std::uniform_int_distribution<size_t> replace_dist(0, MAX_KEYS_PER_CF - 1);
        keys_per_cf_[cf_idx][replace_dist(rng_)] = key;
      }
    }

    // 生成value
    value.resize(896);
    for (int i = 0; i < 896; ++i) {
      value[i] = 'a' + (rng_() % 26);
    }
    
    // 执行写入
    return db->Put(rocksdb::WriteOptions(), cf_handle, key, value);
  }
};

int main(int argc, char* argv[]) {
  // 解析命令行参数
  int64_t total_ops = 1000000;
  int64_t task_size = 50000;
  int num_trees = 10;
  int64_t preload_ops = 10000000;
  std::string preload_dist = "uniform";
  double zipfian_alpha = 0.99;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--total_ops" && i + 1 < argc) {
      total_ops = std::stoll(argv[++i]);
    } else if (arg == "--task_size" && i + 1 < argc) {
      task_size = std::stoll(argv[++i]);
    } else if (arg == "--num_trees" && i + 1 < argc) {
      num_trees = std::stoi(argv[++i]);
    } else if (arg == "--preload_ops" && i + 1 < argc) {
      preload_ops = std::stoll(argv[++i]);
    } else if (arg == "--preload_dist" && i + 1 < argc) {
      preload_dist = argv[++i];
    } else if (arg == "--zipfian_alpha" && i + 1 < argc) {
      zipfian_alpha = std::stod(argv[++i]);
    }
  }
  
  std::cout << "=== RocksDB默认内存分配方案测试 ===" << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << std::endl;
  
  // 创建内存分配方案
  RocksdbDefaultMemoryAllocation memory_allocator(num_trees);
  std::cout << memory_allocator.GetMemoryAllocationInfo() << std::endl;
  
  // 创建数据库
  rocksdb::DB* db;
  rocksdb::Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;
  //options.level_compaction_dynamic_level_bytes = false;
  
  // 设置数据库级别选项
  options.max_background_jobs = 8;
  options.max_subcompactions = 2;
  options.use_direct_reads = true;
  options.use_direct_io_for_flush_and_compaction = true;
  //options.max_open_files = 400000;  // 限制最大打开文件数，避免"Too many open files"错误
  
  // 创建Column Family选项
  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (int i = 0; i < num_trees; ++i) {
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, memory_allocator.GetColumnFamilyOptions(i));
  }
  
  // 清除旧数据库，保证每次从空DB开始
  rocksdb::DestroyDB("/tmp/rocksdb_default_rocksdb", options);

  // 打开数据库
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status s = rocksdb::DB::Open(options, "/tmp/rocksdb_default_rocksdb", cf_descriptors, &handles, &db);

  if (!s.ok()) {
    std::cerr << "打开数据库失败: " << s.ToString() << std::endl;
    return 1;
  }
  
  std::cout << "数据库打开成功" << std::endl;
  
  // 创建工作负载生成器
  WorkloadGenerator workload_gen(num_trees);
  
  // 定义阶段比例：所有阶段都是50%-50%的insert和update操作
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
  
  // 获取工作负载配置
  ROCKSDB_NAMESPACE::WorkloadConfig workload_config = 
      ROCKSDB_NAMESPACE::WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages << "个阶段" << std::endl;

  std::vector<double> stage_total_ops(workload_config.num_stages, 0.0);
  std::vector<double> stage_total_time_s(workload_config.num_stages, 0.0);
  
  // 创建性能指标输出文件
  std::string output_dir = "performance_logs";
  // 创建目录（如果不存在）
  #ifdef _WIN32
    _mkdir(output_dir.c_str());
  #else
    mkdir(output_dir.c_str(), 0755);
  #endif
  
  // 生成文件名：方案名_时间戳.txt
  auto now = std::chrono::system_clock::now();
  auto time_t_val = std::chrono::system_clock::to_time_t(now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/rocksdb_default_"
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();
  
  std::ofstream metrics_out(metrics_file);
  if (!metrics_out.is_open()) {
    std::cerr << "警告: 无法创建性能指标文件: " << metrics_file << std::endl;
  } else {
    // 写入文件头信息
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: rocksdb_default" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << (total_ops / task_size) << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布" << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }

  {
    ROCKSDB_NAMESPACE::PreloadConfig preload_cfg;
    preload_cfg.preload_ops = preload_ops;
    preload_cfg.dist = ROCKSDB_NAMESPACE::ParsePreloadDistribution(preload_dist);
    preload_cfg.zipfian_alpha = zipfian_alpha;
    preload_cfg.max_keys_per_cf = WorkloadGenerator::GetMaxKeysPerCf();
    auto preload_status = ROCKSDB_NAMESPACE::PreloadDatabase(
        db, handles, num_trees, preload_cfg,
        workload_gen.MutableKeysPerCf(),
        workload_gen.MutableRng(),
        &metrics_out);
    if (!preload_status.ok()) {
      std::cerr << "Preload 失败: " << preload_status.ToString() << std::endl;
      return 1;
    }
  }

  // 执行测试
  int64_t ops_completed = 0;
  int64_t num_tasks = total_ops / task_size;
  
  // 在任务循环开始前记录开始时间（排除初始化开销）
  auto start_time = std::chrono::high_resolution_clock::now();
  
  // 累计所有任务的实际执行时间（不包括日志、I/O等开销）
  double total_task_execution_time = 0.0;
  
  // 阶段切换检测
  static int last_stage = -1;
  
  // 用于计算平均性能的变量
  int batch_size = 10;  // 每10个任务计算一次平均
  double batch_total_throughput = 0.0;
  double batch_total_latency = 0.0;
  int batch_count = 0;
  
  std::cout << "开始执行测试..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;
  
  for (int64_t i = 0; i < num_tasks; ++i) {
    auto task_start_time = std::chrono::high_resolution_clock::now();
    
    // 获取当前阶段
    int current_stage = ops_completed / (total_ops / 10);
    if (current_stage >= 10) current_stage = 9;
    
    // 获取CF分布（使用统一配置）
    std::vector<double> cf_distribution = workload_gen.GetAdaptiveCFDistribution(
        ops_completed, total_ops, workload_config);
    
    // 阶段切换日志输出
    double progress = static_cast<double>(ops_completed) / total_ops;
    int workload_stage = workload_config.GetCurrentStage(progress);
    if (workload_stage != last_stage && workload_stage >= 0 && 
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      last_stage = workload_stage;
    }
    
    // 执行任务
    int64_t task_ops = 0;
    double total_latency = 0.0;
    int measured_ops = 0;
    std::vector<double> latency_samples;
    latency_samples.reserve(task_size / 10 + 1);

    for (int64_t j = 0; j < task_size; ++j) {
      // 每10个操作测量一次延迟（提高采样频率以更准确反映延迟信息）
      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution, stage_ratios[current_stage].second);
        auto op_end = std::chrono::high_resolution_clock::now();

        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
            op_end - op_start).count();
        total_latency += op_duration;
        latency_samples.push_back(static_cast<double>(op_duration));
        measured_ops++;
      } else {
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution, stage_ratios[current_stage].second);
      }
      
      if (!s.ok()) {
        std::cerr << "操作失败: " << s.ToString() << std::endl;
        break;
      }
      
      task_ops++;
      ops_completed++;
      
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
    if (workload_stage >= 0 && workload_stage < static_cast<int>(stage_total_ops.size())) {
      stage_total_ops[workload_stage] += static_cast<double>(task_ops);
      stage_total_time_s[workload_stage] += task_duration;
    }
    // 计算平均延迟（微秒），保留更高精度
    double task_latency_us = (measured_ops > 0) ? (total_latency / measured_ops) : 0.0;
    double task_latency_ms = task_latency_us / 1000.0;

    // 计算延迟百分位数（微秒）
    double latency_p50_us = 0.0, latency_p95_us = 0.0, latency_p99_us = 0.0;
    if (!latency_samples.empty()) {
      std::sort(latency_samples.begin(), latency_samples.end());
      size_t n = latency_samples.size();
      latency_p50_us = latency_samples[n * 50 / 100];
      latency_p95_us = latency_samples[n * 95 / 100];
      latency_p99_us = latency_samples[std::min(n * 99 / 100, n - 1)];
    }
    
    // 累计任务执行时间（用于计算准确的整体吞吐量）
    total_task_execution_time += task_duration;
    
    // 写入性能指标到文件
    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed << std::setprecision(2) << task_latency_us
                  << " | " << measured_ops
                  << " | P50=" << std::setprecision(2) << latency_p50_us << " P95=" << latency_p95_us << " P99=" << latency_p99_us << " us"
                  << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]" << std::endl;
      metrics_out.flush();  // 确保立即写入
    }
    
    // 累计用于计算平均性能
    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;  // 使用毫秒单位进行累计
    batch_count++;
    
    // 输出性能指标（每10个任务输出一次）
    if ((i + 1) % 10 == 0) {
      // 计算平均性能
      double avg_throughput = batch_total_throughput / batch_count;
      double avg_latency = batch_total_latency / batch_count;
      
      std::cout << "任务 " << (i + 1) << " 性能指标: 吞吐量=" << task_throughput 
                << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << task_latency_ms 
                << " ms (" << std::setprecision(2) << task_latency_us << " us), 测量操作数=" << measured_ops << std::endl;
      
      // 输出当前CF分布
      std::cout << "  当前CF分布: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      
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
  }
  
  auto end_time = std::chrono::high_resolution_clock::now();
  auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count() / 1000.0;
  
  // 计算整体吞吐量（基于实际任务执行时间，排除日志、I/O等开销）
  double effective_throughput = (total_task_execution_time > 0) ? 
      (total_ops / total_task_execution_time) : 0.0;
  
  // 计算非任务执行时间（日志、I/O等开销）
  double overhead_time = total_duration - total_task_execution_time;
  double overhead_percentage = (total_duration > 0) ? (overhead_time / total_duration * 100.0) : 0.0;
  
  // 输出最终结果
  std::cout << std::endl;
  std::cout << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "任务执行时间: " << total_task_execution_time << " 秒" << std::endl;
  std::cout << "非任务执行时间（日志、I/O等开销）: " << overhead_time << " 秒 (" 
            << overhead_percentage << "%)" << std::endl;
  std::cout << "平均吞吐量（基于任务执行时间，加权平均）: " << effective_throughput << " ops/s" << std::endl;
  std::cout << "平均吞吐量（包含所有开销）: " << (total_ops / total_duration) << " ops/s" << std::endl;

  std::cout << "=== 各阶段平均吞吐量 ===" << std::endl;
  for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
    double avg = (stage_total_time_s[stage_idx] > 0.0)
                     ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                     : 0.0;
    std::cout << "Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
              << workload_config.stages[stage_idx].description << std::endl;
  }
  std::cout << "内存分配方案: RocksDB默认固定分配" << std::endl;
  
  // 写入最终统计到文件
  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 任务执行时间: " << total_task_execution_time << " 秒" << std::endl;
    metrics_out << "# 非任务执行时间（日志、I/O等开销）: " << overhead_time << " 秒 (" 
                << overhead_percentage << "%)" << std::endl;
    metrics_out << "# 平均吞吐量（基于任务执行时间，加权平均）: " << effective_throughput << " ops/s" << std::endl;
    metrics_out << "# 平均吞吐量（包含所有开销）: " << (total_ops / total_duration) << " ops/s" << std::endl;
    metrics_out << "# === 各阶段平均吞吐量 ===" << std::endl;
    for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
      double avg = (stage_total_time_s[stage_idx] > 0.0)
                       ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                       : 0.0;
      metrics_out << "# Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
                  << workload_config.stages[stage_idx].description << std::endl;
    }
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }
  
  // 清理资源
  for (auto* handle : handles) {
    delete handle;
  }
  delete db;
  
  return 0;
}
