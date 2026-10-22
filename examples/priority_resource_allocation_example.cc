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
#include <set>
#include <unordered_map>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#include "rocksdb/db.h"
#include "rocksdb/options.h"
#include "utilities/rlmamlt/priority_backend.h"
#include "utilities/rlmamlt/workload_config.h"
#include "utilities/rlmamlt/preload_workload.h"

// 优先级后台资源分配方案（第 6 方案）：
//   第一层（内存）：equal 均分静态，DB_WRITE_BUFFER_SIZE=16MB / N，运行时不变
//   第二层（后台）：委托给 PriorityBackendPolicy（utilities/rlmamlt/priority_backend.h）
//
// 本 example 特点：无内存动态调整 → already_flushed_cfs 始终为空集传入。

class EqualMemoryAllocation {
 private:
  static constexpr size_t DB_WRITE_BUFFER_SIZE = 16ULL * 1024 * 1024;
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  int num_column_families_;
  size_t write_buffer_size_per_cf_;

 public:
  EqualMemoryAllocation(int num_cfs) : num_column_families_(num_cfs) {
    write_buffer_size_per_cf_ = DB_WRITE_BUFFER_SIZE / num_cfs;

    std::cout << "内存分配（equal 均分静态）:" << std::endl;
    std::cout << "  总DB写缓冲区大小: " << (DB_WRITE_BUFFER_SIZE / (1024 * 1024)) << "MB" << std::endl;
    std::cout << "  LSM树数量: " << num_cfs << std::endl;
    std::cout << "  每棵LSM树write_buffer_size: " << (write_buffer_size_per_cf_ / (1024 * 1024)) << "MB" << std::endl;

    for (int i = 0; i < num_cfs; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      cf_opt.write_buffer_size = write_buffer_size_per_cf_;
      cf_opt.min_write_buffer_number_to_merge = 1;
      cf_opt.target_file_size_base = write_buffer_size_per_cf_;
      cf_opt.max_bytes_for_level_base = write_buffer_size_per_cf_ * 8;
      cf_opt.compression = rocksdb::kNoCompression;
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      cf_opt.level_compaction_dynamic_level_bytes = false;

      // 后台档位初值（NORMAL）由共享模块写入
      ROCKSDB_NAMESPACE::PriorityBackendPolicy::ApplyInitialTierParams(&cf_opt);

      cf_options_.push_back(cf_opt);
    }
  }

  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int cf_index) const {
    return cf_options_[cf_index];
  }
};

class WorkloadGenerator {
 private:
  int num_trees_;
  static constexpr size_t MAX_KEYS_PER_CF = 1000000;
  std::vector<std::vector<std::string>> keys_per_cf_;
  std::mt19937 rng_;

 public:
  std::vector<std::vector<std::string>>& MutableKeysPerCf() { return keys_per_cf_; }
  std::mt19937& MutableRng() { return rng_; }
  static constexpr size_t GetMaxKeysPerCf() { return MAX_KEYS_PER_CF; }

  WorkloadGenerator(int num_trees) : num_trees_(num_trees), rng_(std::random_device{}()) {
    keys_per_cf_.resize(num_trees);
  }

  std::vector<double> GetAdaptiveCFDistribution(int64_t ops_completed, int64_t total_ops,
                                                 const ROCKSDB_NAMESPACE::WorkloadConfig& config) {
    double progress = static_cast<double>(ops_completed) / total_ops;
    return config.GetDistribution(progress);
  }

  rocksdb::Status ExecuteOperation(rocksdb::DB* db,
                                 const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
                                 const std::vector<double>& cf_distribution,
                                 double update_ratio) {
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
    bool is_update = (dist(rng_) < update_ratio) && !keys_per_cf_[cf_idx].empty();

    std::string key, value;
    if (is_update) {
      std::uniform_int_distribution<int> key_dist(0, keys_per_cf_[cf_idx].size() - 1);
      key = keys_per_cf_[cf_idx][key_dist(rng_)];
    } else {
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

    value.resize(896);
    for (int i = 0; i < 896; ++i) {
      value[i] = 'a' + (rng_() % 26);
    }

    return db->Put(rocksdb::WriteOptions(), cf_handle, key, value);
  }
};

int main(int argc, char* argv[]) {
  int64_t total_ops = 1000000;
  int64_t task_size = 50000;
  int num_trees = 10;
  int tier_interval = 5;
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
    } else if (arg == "--tier_interval" && i + 1 < argc) {
      tier_interval = std::stoi(argv[++i]);
    } else if (arg == "--preload_ops" && i + 1 < argc) {
      preload_ops = std::stoll(argv[++i]);
    } else if (arg == "--preload_dist" && i + 1 < argc) {
      preload_dist = argv[++i];
    } else if (arg == "--zipfian_alpha" && i + 1 < argc) {
      zipfian_alpha = std::stod(argv[++i]);
    }
  }

  std::cout << "=== 优先级后台资源分配方案测试 (equal 内存 + priority 后台) ===" << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "档位采样周期: 每 " << tier_interval << " 个任务" << std::endl;
  std::cout << std::endl;

  EqualMemoryAllocation mem_allocator(num_trees);
  ROCKSDB_NAMESPACE::PriorityBackendPolicy backend_policy(num_trees);

  rocksdb::DB* db;
  rocksdb::Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;
  options.max_background_jobs = 8;
  options.max_subcompactions = 2;
  options.use_direct_reads = true;
  options.use_direct_io_for_flush_and_compaction = true;

  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (int i = 0; i < num_trees; ++i) {
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, mem_allocator.GetColumnFamilyOptions(i));
  }

  rocksdb::DestroyDB("/tmp/priority_rocksdb", options);

  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status s = rocksdb::DB::Open(options, "/tmp/priority_rocksdb", cf_descriptors, &handles, &db);
  if (!s.ok()) {
    std::cerr << "打开数据库失败: " << s.ToString() << std::endl;
    return 1;
  }
  std::cout << "数据库打开成功" << std::endl;

  WorkloadGenerator workload_gen(num_trees);
  std::vector<std::pair<double, double>> stage_ratios(10, {0.5, 0.5});

  ROCKSDB_NAMESPACE::WorkloadConfig workload_config =
      ROCKSDB_NAMESPACE::WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages << "个阶段" << std::endl;

  std::vector<double> stage_total_ops(workload_config.num_stages, 0.0);
  std::vector<double> stage_total_time_s(workload_config.num_stages, 0.0);

  std::string output_dir = "performance_logs";
  #ifdef _WIN32
    _mkdir(output_dir.c_str());
  #else
    mkdir(output_dir.c_str(), 0755);
  #endif

  auto now = std::chrono::system_clock::now();
  auto time_t_val = std::chrono::system_clock::to_time_t(now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/priority_"
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();

  std::ofstream metrics_out(metrics_file);
  if (metrics_out.is_open()) {
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: priority (equal memory + priority backend)" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << (total_ops / task_size) << std::endl;
    metrics_out << "# 档位采样周期: 每 " << tier_interval << " 个任务" << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布 | 档位" << std::endl;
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

  auto start_time = std::chrono::high_resolution_clock::now();
  int64_t ops_completed = 0;
  int64_t num_tasks = total_ops / task_size;

  static int last_stage = -1;

  double batch_total_throughput = 0.0;
  double batch_total_latency = 0.0;
  int batch_count = 0;

  std::cout << "开始执行测试..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;

  for (int64_t i = 0; i < num_tasks; ++i) {
    auto task_start_time = std::chrono::high_resolution_clock::now();

    int current_stage = ops_completed / (total_ops / 10);
    if (current_stage >= 10) current_stage = 9;

    std::vector<double> cf_distribution = workload_gen.GetAdaptiveCFDistribution(
        ops_completed, total_ops, workload_config);

    double progress = static_cast<double>(ops_completed) / total_ops;
    int workload_stage = workload_config.GetCurrentStage(progress);
    bool stage_changed = false;
    if (workload_stage != last_stage && workload_stage >= 0 &&
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      last_stage = workload_stage;
      stage_changed = true;
    }

    if (stage_changed) {
      backend_policy.ResetHysteresis();
    }
    bool sample_now = ((i + 1) % tier_interval == 0) || stage_changed;
    if (sample_now) {
      std::set<int> already_flushed;  // 本 example 无内存动态调整，恒为空
      backend_policy.EvaluateAndApplyTier(db, handles, cf_distribution,
                                          &already_flushed, &metrics_out);
    }

    int64_t task_ops = 0;
    double total_latency = 0.0;
    int measured_ops = 0;
    std::vector<double> latency_samples;
    latency_samples.reserve(task_size / 10 + 1);

    for (int64_t j = 0; j < task_size; ++j) {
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

      if (ops_completed % 1000000 == 0) {
        std::cout << "已完成 " << ops_completed << "/" << total_ops << " 操作" << std::endl;
      }
    }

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

    double latency_p50_us = 0.0, latency_p95_us = 0.0, latency_p99_us = 0.0;
    if (!latency_samples.empty()) {
      std::sort(latency_samples.begin(), latency_samples.end());
      size_t n = latency_samples.size();
      latency_p50_us = latency_samples[n * 50 / 100];
      latency_p95_us = latency_samples[n * 95 / 100];
      latency_p99_us = latency_samples[std::min(n * 99 / 100, n - 1)];
    }

    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed << std::setprecision(2) << task_latency_us
                  << " | " << measured_ops
                  << " | P50=" << std::setprecision(2) << latency_p50_us << " P95=" << latency_p95_us << " P99=" << latency_p99_us << " us"
                  << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]";
      metrics_out << " | tiers=[";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << ROCKSDB_NAMESPACE::TierName(backend_policy.GetCurrentTier(k));
        if (k < num_trees - 1) metrics_out << ",";
      }
      metrics_out << "]" << std::endl;
      metrics_out.flush();
    }

    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;
    batch_count++;

    if ((i + 1) % 10 == 0) {
      double avg_throughput = batch_total_throughput / batch_count;
      double avg_latency = batch_total_latency / batch_count;

      std::cout << "任务 " << (i + 1) << " 性能指标: 吞吐量=" << task_throughput
                << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << task_latency_ms
                << " ms (" << std::setprecision(2) << task_latency_us << " us), 测量操作数=" << measured_ops << std::endl;

      std::cout << "  当前档位: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << ROCKSDB_NAMESPACE::TierName(backend_policy.GetCurrentTier(k));
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;

      std::cout << "  批次平均性能 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1)
                << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << avg_latency << " ms" << std::endl;

      if (metrics_out.is_open()) {
        metrics_out << "# 批次平均 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1)
                    << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(2) << (avg_latency * 1000.0) << " us" << std::endl;
        metrics_out.flush();
      }

      batch_total_throughput = 0.0;
      batch_total_latency = 0.0;
      batch_count = 0;
    }
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count() / 1000.0;

  std::cout << std::endl;
  std::cout << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
  std::cout << "方案: equal 内存 + priority 后台" << std::endl;

  std::cout << "=== 各阶段平均吞吐量 ===" << std::endl;
  for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
    double avg = (stage_total_time_s[stage_idx] > 0.0)
                     ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                     : 0.0;
    std::cout << "Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
              << workload_config.stages[stage_idx].description << std::endl;
  }

  std::cout << "最终档位:" << std::endl;
  for (int i = 0; i < num_trees; ++i) {
    std::cout << "  CF" << i << ": " << ROCKSDB_NAMESPACE::TierName(backend_policy.GetCurrentTier(i)) << std::endl;
  }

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
    metrics_out << "# === 最终档位 ===" << std::endl;
    for (int i = 0; i < num_trees; ++i) {
      metrics_out << "# CF" << i << ": " << ROCKSDB_NAMESPACE::TierName(backend_policy.GetCurrentTier(i)) << std::endl;
    }
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }

  for (auto* handle : handles) {
    delete handle;
  }
  delete db;

  return 0;
}
