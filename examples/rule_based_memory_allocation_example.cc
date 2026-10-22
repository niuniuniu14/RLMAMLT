#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <thread>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <iomanip>
#include <fstream>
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

// 基于规则的内存分配方案：根据写操作占比分配内存
class RuleBasedMemoryAllocation {
private:
  static constexpr size_t DB_WRITE_BUFFER_SIZE = 16ULL * 1024 * 1024; // 16MB总DB写缓冲区大小
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  int num_column_families_;
  
  // 写操作统计
  std::vector<long long> write_counts_per_cf_;
  long long total_write_count_;
  
  // 内存分配历史
  std::vector<std::vector<double>> allocation_history_;
  std::vector<double> current_allocation_;
  
public:
  RuleBasedMemoryAllocation(int num_cfs) : num_column_families_(num_cfs) {
    write_counts_per_cf_.resize(num_cfs, 0);
    total_write_count_ = 0;
    current_allocation_.resize(num_cfs, 1.0 / num_cfs);  // 初始均匀分配
    
    std::cout << "基于规则的内存分配方案:" << std::endl;
    std::cout << "  总DB写缓冲区大小: " << (DB_WRITE_BUFFER_SIZE / (1024*1024)) << "MB" << std::endl;
    std::cout << "  LSM树数量: " << num_cfs << std::endl;
    std::cout << "  分配规则: 按写操作占比分配" << std::endl;
    std::cout << "  更新频率: 每个任务更新" << std::endl;
    
    // 初始化均匀分配
    InitializeUniformAllocation();
  }
  
  // 初始化均匀分配
  void InitializeUniformAllocation() {
    cf_options_.clear();
    // 计算每棵LSM树分配的write buffer size
    size_t write_buffer_size = DB_WRITE_BUFFER_SIZE / num_column_families_;
    
    for (int i = 0; i < num_column_families_; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      
      cf_opt.write_buffer_size = write_buffer_size;
      cf_opt.max_write_buffer_number = 3;
      cf_opt.min_write_buffer_number_to_merge = 1;
      // target_file_size_base 等于 write_buffer_size
      cf_opt.target_file_size_base = write_buffer_size;
      // max_bytes_for_level_base 等于  * target_file_size_base
      cf_opt.max_bytes_for_level_base = write_buffer_size * 8;
      cf_opt.level0_file_num_compaction_trigger = 4;
      cf_opt.level0_slowdown_writes_trigger = 20;
      cf_opt.level0_stop_writes_trigger = 36;
      cf_opt.compression = rocksdb::kNoCompression;
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      cf_opt.level_compaction_dynamic_level_bytes = false;
      
      cf_options_.push_back(cf_opt);
    }
  }
  
  // 记录写操作
  void RecordWriteOperation(int cf_index) {
    if (cf_index >= 0 && cf_index < num_column_families_) {
      write_counts_per_cf_[cf_index]++;
      total_write_count_++;
    }
  }
  
  // 根据写操作占比更新内存分配
  void UpdateMemoryAllocation() {
    if (total_write_count_ == 0) {
      return;  // 没有写操作，保持当前分配
    }
    
    // 计算写操作占比
    std::vector<double> write_ratios(num_column_families_);
    for (int i = 0; i < num_column_families_; ++i) {
      write_ratios[i] = static_cast<double>(write_counts_per_cf_[i]) / total_write_count_;
    }
    
    // 应用平滑因子，避免分配变化过于剧烈
    double smoothing_factor = 0.3;  // 30%的新信息，70%的历史信息
    for (int i = 0; i < num_column_families_; ++i) {
      current_allocation_[i] = smoothing_factor * write_ratios[i] + 
                              (1.0 - smoothing_factor) * current_allocation_[i];
    }
    
    // 确保分配总和为1
    double total_allocation = 0.0;
    for (int i = 0; i < num_column_families_; ++i) {
      total_allocation += current_allocation_[i];
    }
    
    if (total_allocation > 0) {
      for (int i = 0; i < num_column_families_; ++i) {
        current_allocation_[i] /= total_allocation;
      }
    }
    
    // 记录分配历史
    allocation_history_.push_back(current_allocation_);
    
    // 更新Column Family选项
    for (int i = 0; i < num_column_families_; ++i) {
      // current_allocation_[i] 是每棵树的write buffer size占比
      // 计算每棵树的write_buffer_size = 占比 × 总DB写缓冲区大小
      size_t new_write_buffer_size = static_cast<size_t>(current_allocation_[i] * DB_WRITE_BUFFER_SIZE);
      
      // 确保在合理范围内
      const size_t MIN_WRITE_BUFFER_SIZE = 64 * 1024;  // 64KB
      const size_t MAX_WRITE_BUFFER_SIZE = DB_WRITE_BUFFER_SIZE;  // 不超过总预算
      
      new_write_buffer_size = std::max(MIN_WRITE_BUFFER_SIZE, new_write_buffer_size);
      new_write_buffer_size = std::min(MAX_WRITE_BUFFER_SIZE, new_write_buffer_size);
      
      cf_options_[i].write_buffer_size = new_write_buffer_size;
      // target_file_size_base 等于 write_buffer_size
      cf_options_[i].target_file_size_base = new_write_buffer_size;
      // max_bytes_for_level_base 等于 8 * target_file_size_base
      cf_options_[i].max_bytes_for_level_base = new_write_buffer_size * 8;
    }
  }
  
  // 获取当前内存分配
  std::vector<double> GetCurrentAllocation() const {
    return current_allocation_;
  }
  
  // 获取写操作统计
  std::vector<double> GetWriteRatios() const {
    if (total_write_count_ == 0) {
      return std::vector<double>(num_column_families_, 1.0 / num_column_families_);
    }
    
    std::vector<double> ratios(num_column_families_);
    for (int i = 0; i < num_column_families_; ++i) {
      ratios[i] = static_cast<double>(write_counts_per_cf_[i]) / total_write_count_;
    }
    return ratios;
  }
  
  // 获取Column Family选项
  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int cf_index) const {
    return cf_options_[cf_index];
  }
  
  // 获取内存分配信息
  std::string GetMemoryAllocationInfo() const {
    std::string info = "基于规则的内存分配方案:\n";
    info += "  总DB写缓冲区大小: " + std::to_string(DB_WRITE_BUFFER_SIZE / (1024*1024)) + "MB\n";
    info += "  LSM树数量: " + std::to_string(num_column_families_) + "\n";
    info += "  总写操作数: " + std::to_string(total_write_count_) + "\n";
    info += "  分配规则: 按写操作占比分配\n";
    
    return info;
  }
  
  // 获取分配统计信息
  std::string GetAllocationStats() const {
    if (allocation_history_.empty()) {
      return "无分配历史";
    }
    
    std::string stats = "分配统计:\n";
    stats += "  更新次数: " + std::to_string(allocation_history_.size()) + "\n";
    stats += "  总写操作数: " + std::to_string(total_write_count_) + "\n";
    
    // 计算分配变化程度
    if (allocation_history_.size() > 1) {
      double total_change = 0.0;
      for (int i = 0; i < num_column_families_; ++i) {
        double change = std::abs(current_allocation_[i] - allocation_history_[0][i]);
        total_change += change;
      }
      stats += "  总分配变化: " + std::to_string(total_change * 100) + "%\n";
    }
    
    return stats;
  }
  
  // 重置统计信息
  void ResetStatistics() {
    std::fill(write_counts_per_cf_.begin(), write_counts_per_cf_.end(), 0);
    total_write_count_ = 0;
  }
};

// 工作负载生成器（与其他示例保持一致）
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
                                                 const rocksdb::WorkloadConfig& config) {
    double progress = static_cast<double>(ops_completed) / total_ops;
    return config.GetDistribution(progress);
  }
  
  // 执行数据库操作
  rocksdb::Status ExecuteOperation(rocksdb::DB* db, 
                                 const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
                                 const std::vector<double>& cf_distribution,
                                 double update_ratio,
                                 RuleBasedMemoryAllocation& memory_allocator) {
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
    rocksdb::Status status = db->Put(rocksdb::WriteOptions(), cf_handle, key, value);
    
    // 记录写操作统计
    if (status.ok()) {
      memory_allocator.RecordWriteOperation(cf_idx);
    }
    
    return status;
  }
};

int main(int argc, char* argv[]) {
  // 解析命令行参数
  int64_t total_ops = 1000000;
  int64_t task_size = 50000;
  int num_trees = 10;
  int update_interval = 1;  // 每个任务更新一次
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
    } else if (arg == "--update_interval" && i + 1 < argc) {
      update_interval = std::stoi(argv[++i]);
    } else if (arg == "--preload_ops" && i + 1 < argc) {
      preload_ops = std::stoll(argv[++i]);
    } else if (arg == "--preload_dist" && i + 1 < argc) {
      preload_dist = argv[++i];
    } else if (arg == "--zipfian_alpha" && i + 1 < argc) {
      zipfian_alpha = std::stod(argv[++i]);
    }
  }
  
  std::cout << "=== 基于规则的内存分配方案测试 ===" << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "更新间隔: " << update_interval << " 个任务" << std::endl;
  std::cout << std::endl;
  
  // 创建基于规则的内存分配方案
  RuleBasedMemoryAllocation memory_allocator(num_trees);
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
  //options.max_open_files = 100000;  // 限制最大打开文件数，避免"Too many open files"错误
  
  // 创建Column Family选项
  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (int i = 0; i < num_trees; ++i) {
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, memory_allocator.GetColumnFamilyOptions(i));
  }
  
  // 清除旧数据库，保证每次从空DB开始
  rocksdb::DestroyDB("/tmp/rule_based_rocksdb", options);

  // 打开数据库
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status s = rocksdb::DB::Open(options, "/tmp/rule_based_rocksdb", cf_descriptors, &handles, &db);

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
  rocksdb::WorkloadConfig workload_config = 
      rocksdb::WorkloadConfigGenerator::GetConfig(num_trees);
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
  filename_ss << output_dir << "/rule_based_" 
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();
  
  std::ofstream metrics_out(metrics_file);
  if (!metrics_out.is_open()) {
    std::cerr << "警告: 无法创建性能指标文件: " << metrics_file << std::endl;
  } else {
    // 写入文件头信息
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: rule_based" << std::endl;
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
  auto start_time = std::chrono::high_resolution_clock::now();
  int64_t ops_completed = 0;
  int64_t num_tasks = total_ops / task_size;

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
      // 每10个操作测量一次延迟
      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution, stage_ratios[current_stage].second, memory_allocator);
        auto op_end = std::chrono::high_resolution_clock::now();

        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
            op_end - op_start).count();
        total_latency += op_duration;
        latency_samples.push_back(static_cast<double>(op_duration));
        measured_ops++;
      } else {
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution, stage_ratios[current_stage].second, memory_allocator);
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
      metrics_out.flush();
    }

    // 累计用于计算平均性能
    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;
    batch_count++;

    // 基于规则的内存分配：定期更新内存分配
    if ((i + 1) % update_interval == 0) {
      std::cout << "=== 基于规则的内存分配更新 (任务 " << (i + 1) << ") ===" << std::endl;

      // 更新内存分配
      memory_allocator.UpdateMemoryAllocation();

      // 获取写操作占比和内存分配
      std::vector<double> write_ratios = memory_allocator.GetWriteRatios();
      std::vector<double> memory_allocation = memory_allocator.GetCurrentAllocation();

      std::cout << "  当前吞吐量: " << task_throughput << " ops/s" << std::endl;
      std::cout << "  写操作占比: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << std::fixed << std::setprecision(1) << (write_ratios[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;

      std::cout << "  内存分配: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << std::fixed << std::setprecision(1) << (memory_allocation[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;

      // 计算分配与写操作的匹配度
      double allocation_match = 0.0;
      for (int k = 0; k < num_trees; ++k) {
        allocation_match += std::min(write_ratios[k], memory_allocation[k]);
      }
      std::cout << "  分配匹配度: " << std::fixed << std::setprecision(3) << allocation_match << " (1.0为完美匹配)" << std::endl;

      // 使用 SetOptions 动态更新内存分配（避免重新打开数据库）
      for (int k = 0; k < num_trees; ++k) {
        const rocksdb::ColumnFamilyOptions& cf_opt = memory_allocator.GetColumnFamilyOptions(k);
        std::unordered_map<std::string, std::string> new_options;
        new_options["write_buffer_size"] = std::to_string(cf_opt.write_buffer_size);
        new_options["target_file_size_base"] = std::to_string(cf_opt.target_file_size_base);
        new_options["max_bytes_for_level_base"] = std::to_string(cf_opt.max_bytes_for_level_base);

        rocksdb::Status opt_status = db->SetOptions(handles[k], new_options);
        if (!opt_status.ok()) {
          std::cerr << "警告: 更新CF " << k << " 的内存分配失败: " << opt_status.ToString() << std::endl;
        }
      }

      std::cout << "  内存分配已更新" << std::endl;
    }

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
  
  // 输出最终结果
  std::cout << std::endl;
  std::cout << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
  std::cout << "内存分配方案: 基于规则的内存分配" << std::endl;

  std::cout << "=== 各阶段平均吞吐量 ===" << std::endl;
  for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
    double avg = (stage_total_time_s[stage_idx] > 0.0)
                     ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                     : 0.0;
    std::cout << "Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
              << workload_config.stages[stage_idx].description << std::endl;
  }
  
  // 输出分配统计信息
  std::cout << std::endl;
  std::cout << memory_allocator.GetAllocationStats() << std::endl;
  
  // 写入最终统计到文件
  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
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
