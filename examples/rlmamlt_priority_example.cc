#include <iostream>
#include <string>
#include <vector>
#include <set>
#include <algorithm>
#include <random>
#include <thread>
#include <chrono>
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
#include "rocksdb/rlmamlt.h"
#include "utilities/rlmamlt/workload_config.h"
#include "utilities/rlmamlt/preload_workload.h"
#include "utilities/rlmamlt/priority_backend.h"

namespace ROCKSDB_NAMESPACE {
extern Status InitializeRLMAMLT(DB* db, const std::string& server_ip, int server_port);
extern Status ShutdownRLMAMLT();
extern Status ProcessWriteBatchWithRLMAMLT(const WriteBatch* batch, const WriteOptions& write_options);
}

using namespace ROCKSDB_NAMESPACE;

// 组合方案：rlmamlt 内存 + priority 后台
//   第一层（内存，异步）：RLMAMLT 嵌入式 background allocation worker 独立线程调
//                          write_buffer_size 等；主循环不做内存 SetOptions
//   第二层（后台，同步）：主循环按 tier_interval 采样 priority 档位
//
// 由于内存调整在后台线程完成，主循环无法与之协调 pre-flush 时序；
// 因此每次调用 PriorityBackendPolicy 时传入空 already_flushed 集合。
//
// 持久化隔离：进程启动即 setenv RLMAMLT_EMBEDDED_BASE_DIR=~/.rlmamlt_embedded_priority，
// 让 Python 侧 rlmamlt_embedded.py 把 model_<N>/replay_buffer_<N>/state_<N>
// 建到独立目录下，避免与纯 rlmamlt_example 共享/污染训练状态。

int main(int argc, char** argv) {
  // 必须在 RLMAMLTManager 初始化（进而 Py_Initialize / import rlmamlt_embedded）之前 setenv
  {
    const char* home = std::getenv("HOME");
    std::string base_dir = std::string(home ? home : "") + "/.rlmamlt_embedded_priority";
    setenv("RLMAMLT_EMBEDDED_BASE_DIR", base_dir.c_str(), 1);
  }

  std::string db_path = "/tmp/rocksdb_rlmamlt_priority_example";
  std::string server_ip = "127.0.0.1";
  int server_port = 8765;
  int num_trees = 5;
  int64_t total_ops = 10000000;
  int64_t task_size = 50000;
  int tier_interval = 5;
  int64_t preload_ops = 10000000;
  std::string preload_dist = "uniform";
  double zipfian_alpha = 0.99;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--db_path" && i + 1 < argc) db_path = argv[++i];
    else if (arg == "--server_ip" && i + 1 < argc) server_ip = argv[++i];
    else if (arg == "--server_port" && i + 1 < argc) server_port = std::stoi(argv[++i]);
    else if (arg == "--num_trees" && i + 1 < argc) num_trees = std::stoi(argv[++i]);
    else if (arg == "--total_ops" && i + 1 < argc) total_ops = std::stoll(argv[++i]);
    else if (arg == "--task_size" && i + 1 < argc) task_size = std::stoll(argv[++i]);
    else if (arg == "--tier_interval" && i + 1 < argc) tier_interval = std::stoi(argv[++i]);
    else if (arg == "--preload_ops" && i + 1 < argc) preload_ops = std::stoll(argv[++i]);
    else if (arg == "--preload_dist" && i + 1 < argc) preload_dist = argv[++i];
    else if (arg == "--zipfian_alpha" && i + 1 < argc) zipfian_alpha = std::stod(argv[++i]);
  }

  std::cout << "=== rlmamlt 内存 + priority 后台组合方案测试 ===" << std::endl;
  std::cout << "数据库路径: " << db_path << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "每个任务的操作数: " << task_size << std::endl;
  std::cout << "priority 档位采样周期: " << tier_interval << " 个任务" << std::endl;

  WorkloadConfig workload_config = WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages << "个阶段" << std::endl;

  std::vector<double> stage_total_ops(workload_config.num_stages, 0.0);
  std::vector<double> stage_total_time_s(workload_config.num_stages, 0.0);

  Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;
  options.max_background_jobs = 8;
  options.max_subcompactions = 2;
  options.use_direct_reads = true;
  options.use_direct_io_for_flush_and_compaction = true;

  static constexpr size_t DB_WRITE_BUFFER_SIZE = 32ULL * 1024 * 1024;
  size_t write_buffer_size_per_cf = DB_WRITE_BUFFER_SIZE / num_trees;
  ColumnFamilyOptions cf_options;
  cf_options.write_buffer_size = write_buffer_size_per_cf;
  cf_options.min_write_buffer_number_to_merge = 1;
  cf_options.target_file_size_base = write_buffer_size_per_cf;
  cf_options.max_bytes_for_level_base = write_buffer_size_per_cf * 8;
  cf_options.compression = rocksdb::kNoCompression;
  cf_options.compaction_style = rocksdb::kCompactionStyleLevel;
  cf_options.level_compaction_dynamic_level_bytes = false;

  // 后台档位初值（NORMAL）由共享模块写入
  PriorityBackendPolicy::ApplyInitialTierParams(&cf_options);

  std::vector<ColumnFamilyDescriptor> column_families;
  column_families.push_back(ColumnFamilyDescriptor("default", cf_options));
  for (int i = 1; i < num_trees; ++i) {
    std::string cf_name = "tree_" + std::to_string(i);
    column_families.push_back(ColumnFamilyDescriptor(cf_name, cf_options));
  }

  DestroyDB(db_path, options);

  DB* db;
  std::vector<ColumnFamilyHandle*> handles;
  Status s = DB::Open(options, db_path, column_families, &handles, &db);
  if (!s.ok()) {
    std::cerr << "无法打开数据库: " << s.ToString() << std::endl;
    return 1;
  }

  PriorityBackendPolicy backend_policy(num_trees);

  auto* manager = RLMAMLTManager::GetInstance();
  bool use_embedded_with_background_worker = false;
  if (manager) {
    int state_dim = 2 * num_trees + 1;
    int action_dim = num_trees;
    Status init_status = manager->InitializeEmbedded(state_dim, action_dim);
    if (!init_status.ok()) {
      std::cerr << "初始化嵌入模式失败: " << init_status.ToString() << std::endl;
      manager->Initialize("127.0.0.1", 8765);
      s = InitializeRLMAMLT(db, server_ip, server_port);
      if (!s.ok()) {
        std::cerr << "无法初始化RLMAMLT系统: " << s.ToString() << std::endl;
        for (auto* h : handles) delete h;
        delete db;
        return 1;
      }
    } else {
      std::cout << "已启用嵌入模式（无需Python服务器）" << std::endl;
      use_embedded_with_background_worker = true;
    }

    manager->RegisterColumnFamily(0, db->DefaultColumnFamily());
    for (size_t i = 0; i < handles.size(); ++i) {
      manager->RegisterColumnFamily(handles[i]->GetID(), handles[i]);
      std::cout << "注册Column Family: ID=" << handles[i]->GetID()
                << ", Name=" << handles[i]->GetName() << std::endl;
    }

    if (use_embedded_with_background_worker) {
      manager->StartBackgroundAllocationWorker(db);
      std::cout << "已启动后台分配线程（与写入并行）" << std::endl;
      Status init_alloc = manager->UpdateMemoryAllocation(db);
      if (!init_alloc.ok()) {
        std::cout << "初始内存分配失败（继续执行）: " << init_alloc.ToString() << std::endl;
      }
    } else {
      manager->StartPerformanceMonitoring(db);
      std::cout << "已启动性能监控线程（socket模式）" << std::endl;
    }
  }

  int64_t ops_completed = 0;
  int64_t task_ops = 0;
  int current_stage = 0;
  int64_t stage_size = total_ops / 10;
  int64_t num_tasks = total_ops / task_size;

  auto start_time = std::chrono::high_resolution_clock::now();

  std::vector<std::pair<double, double>> stage_ratios(10, {0.5, 0.5});

  static constexpr size_t MAX_KEYS_PER_CF = 1000000;
  std::vector<std::vector<std::string>> keys_per_cf(num_trees);

  std::mt19937 rng(std::random_device{}());
  std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

  int last_stage_bp = -1;

  auto get_adaptive_cf_distribution = [&workload_config, &ops_completed, total_ops]() -> std::vector<double> {
    double progress = static_cast<double>(ops_completed) / static_cast<double>(total_ops);
    static int last_stage = -1;
    int workload_stage = workload_config.GetCurrentStage(progress);
    if (workload_stage != last_stage && workload_stage >= 0 &&
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      last_stage = workload_stage;
    }
    return workload_config.GetDistribution(progress);
  };

  std::string output_dir = "performance_logs";
  #ifdef _WIN32
    _mkdir(output_dir.c_str());
  #else
    mkdir(output_dir.c_str(), 0755);
  #endif

  auto file_now = std::chrono::system_clock::now();
  auto file_time_t = std::chrono::system_clock::to_time_t(file_now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/rlmamlt_priority_"
              << std::put_time(std::localtime(&file_time_t), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();

  std::ofstream metrics_out(metrics_file);
  if (metrics_out.is_open()) {
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: rlmamlt_priority (rlmamlt memory + priority backend)" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << num_tasks << std::endl;
    metrics_out << "# priority 档位采样周期: " << tier_interval << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布 | 档位" << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }

  {
    ROCKSDB_NAMESPACE::PreloadConfig preload_cfg;
    preload_cfg.preload_ops = preload_ops;
    preload_cfg.dist = ROCKSDB_NAMESPACE::ParsePreloadDistribution(preload_dist);
    preload_cfg.zipfian_alpha = zipfian_alpha;
    preload_cfg.max_keys_per_cf = MAX_KEYS_PER_CF;
    auto preload_status = ROCKSDB_NAMESPACE::PreloadDatabase(
        db, handles, num_trees, preload_cfg, keys_per_cf, rng, &metrics_out);
    if (!preload_status.ok()) {
      std::cerr << "Preload 失败: " << preload_status.ToString() << std::endl;
      return 1;
    }
  }

  std::cout << "开始生成工作负载..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;

  double batch_total_throughput = 0.0;
  double batch_total_latency = 0.0;
  int batch_count = 0;

  for (int64_t i = 0; i < num_tasks; ++i) {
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

    auto task_start_time = std::chrono::high_resolution_clock::now();
    task_ops = 0;

    std::vector<int64_t> cf_operation_counts(num_trees, 0);

    current_stage = static_cast<int>(ops_completed / stage_size);
    if (current_stage >= 10) current_stage = 9;
    double update_ratio = stage_ratios[current_stage].second;

    std::vector<double> cf_distribution = get_adaptive_cf_distribution();

    // priority 档位采样：阶段切换需 reset hysteresis
    double progress = static_cast<double>(ops_completed) / static_cast<double>(total_ops);
    int workload_stage = workload_config.GetCurrentStage(progress);
    bool stage_changed = (workload_stage != last_stage_bp);
    last_stage_bp = workload_stage;
    if (stage_changed) backend_policy.ResetHysteresis();

    bool sample_now = ((i + 1) % tier_interval == 0) || stage_changed;
    if (sample_now) {
      // 内存在后台线程独立更新，主线程无法协调 pre-flush → 空集合
      std::set<int> already_flushed;
      backend_policy.EvaluateAndApplyTier(db, handles, cf_distribution,
                                          &already_flushed, &metrics_out);
    }

    double total_latency = 0.0;
    int measured_ops = 0;
    std::vector<double> latency_samples;
    latency_samples.reserve(task_size / 10 + 1);

    for (int64_t j = 0; j < task_size; ++j) {
      double random_val = uniform_dist(rng);
      double cumulative = 0.0;
      int cf_idx = 0;
      for (int k = 0; k < num_trees; ++k) {
        cumulative += cf_distribution[k];
        if (random_val < cumulative) { cf_idx = k; break; }
      }
      ColumnFamilyHandle* cf_handle = handles[cf_idx];

      bool is_update = uniform_dist(rng) < update_ratio && !keys_per_cf[cf_idx].empty();
      std::string key;
      if (is_update) {
        std::uniform_int_distribution<int> key_dist(0, keys_per_cf[cf_idx].size() - 1);
        key = keys_per_cf[cf_idx][key_dist(rng)];
      } else {
        std::string base = "tree_" + std::to_string(cf_idx) + ":key:" + std::to_string(rng() % 1000000000);
        if (base.size() < 128) base.resize(128, '0');
        else if (base.size() > 128) base.resize(128);
        key = base;
        if (keys_per_cf[cf_idx].size() < MAX_KEYS_PER_CF) {
          keys_per_cf[cf_idx].push_back(key);
        } else {
          std::uniform_int_distribution<size_t> replace_dist(0, MAX_KEYS_PER_CF - 1);
          keys_per_cf[cf_idx][replace_dist(rng)] = key;
        }
      }

      std::string value(896, 'v');
      for (int l = 0; l < 896; ++l) value[l] = 'a' + (rng() % 26);

      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = db->Put(WriteOptions(), cf_handle, key, value);
        auto op_end = std::chrono::high_resolution_clock::now();
        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(op_end - op_start).count();
        total_latency += op_duration;
        latency_samples.push_back(static_cast<double>(op_duration));
        measured_ops++;
      } else {
        s = db->Put(WriteOptions(), cf_handle, key, value);
      }

      if (!s.ok()) {
        std::cerr << "写入失败: " << s.ToString() << std::endl;
        break;
      }

      if (task_manager) {
        std::string operation_type = is_update ? "update" : "insert";
        task_manager->ReportOperation(operation_type, cf_idx);
      }

      cf_operation_counts[cf_idx]++;
      ops_completed++;
      task_ops++;

      if (ops_completed % 1000000 == 0) {
        std::cout << "已完成 " << ops_completed << "/" << total_ops << " 操作" << std::endl;
      }
    }

    auto task_end_time = std::chrono::high_resolution_clock::now();
    auto task_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        task_end_time - task_start_time).count() / 1000.0;
    double task_throughput = task_ops / task_duration;
    {
      double p = static_cast<double>(ops_completed) / static_cast<double>(total_ops);
      int cur_stage = workload_config.GetCurrentStage(p);
      if (cur_stage >= 0 && cur_stage < static_cast<int>(stage_total_ops.size())) {
        stage_total_ops[cur_stage] += static_cast<double>(task_ops);
        stage_total_time_s[cur_stage] += task_duration;
      }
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
    double latency_p50_ms = latency_p50_us / 1000.0;
    double latency_p95_ms = latency_p95_us / 1000.0;
    double latency_p99_ms = latency_p99_us / 1000.0;

    std::vector<double> current_cf_distribution = get_adaptive_cf_distribution();

    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed << std::setprecision(2) << task_latency_us
                  << " | " << measured_ops
                  << " | P50=" << std::setprecision(2) << latency_p50_us
                  << " P95=" << latency_p95_us << " P99=" << latency_p99_us << " us"
                  << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (current_cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]";
      metrics_out << " | tiers=[";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << TierName(backend_policy.GetCurrentTier(k));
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

      std::cout << "任务 " << (i + 1) << " 延迟采样: 测量了 " << measured_ops
                << "/" << task_ops << " 个操作, 平均延迟=" << std::fixed << std::setprecision(4) << task_latency_ms
                << " ms, P50=" << std::setprecision(2) << latency_p50_us
                << " P95=" << latency_p95_us << " P99=" << latency_p99_us << " us" << std::endl;
      std::cout << "  吞吐量=" << task_throughput << " ops/s" << std::endl;

      std::cout << "  当前档位: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << TierName(backend_policy.GetCurrentTier(k));
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;

      std::cout << "  批次平均性能 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1)
                << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << avg_latency << " ms" << std::endl;

      if (metrics_out.is_open()) {
        metrics_out << "# 批次平均 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1)
                    << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟="
                    << std::fixed << std::setprecision(2) << (avg_latency * 1000.0) << " us" << std::endl;
        metrics_out.flush();
      }

      batch_total_throughput = 0.0;
      batch_total_latency = 0.0;
      batch_count = 0;
    }

    if (task_manager) {
      try {
        task_manager->ReportLatency(task_latency_ms);
        if (use_embedded_with_background_worker) {
          task_manager->LogEmbeddedMainThreadWriteEnd(static_cast<uint32_t>(i + 1), task_duration);
          task_manager->SubmitTaskCompletionData(task_throughput, task_latency_ms,
                                                  latency_p50_ms, latency_p95_ms, latency_p99_ms);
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
    std::cout << "  CF" << i << ": " << TierName(backend_policy.GetCurrentTier(i)) << std::endl;
  }

  if (manager && use_embedded_with_background_worker) {
    manager->StopBackgroundAllocationWorker();
  }

  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << total_throughput << " ops/s" << std::endl;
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
      metrics_out << "# CF" << i << ": " << TierName(backend_policy.GetCurrentTier(i)) << std::endl;
    }
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }

  s = ShutdownRLMAMLT();
  if (!s.ok()) {
    std::cerr << "关闭RLMAMLT系统失败: " << s.ToString() << std::endl;
  }

  for (auto* handle : handles) delete handle;
  delete db;
  return 0;
}
