// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#include "utilities/rlmamlt/preload_workload.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "rocksdb/options.h"

namespace ROCKSDB_NAMESPACE {

// ---------------- ZipfianGenerator ----------------

ZipfianGenerator::ZipfianGenerator(double alpha) {
  sum_probs_.assign(kCDFBuckets + 1, 0.0);
  double c = 0.0;
  for (int64_t i = 1; i <= kCDFBuckets; ++i) {
    c += 1.0 / std::pow(static_cast<double>(i), alpha);
  }
  c = 1.0 / c;
  sum_probs_[0] = 0.0;
  for (int64_t i = 1; i <= kCDFBuckets; ++i) {
    sum_probs_[i] = sum_probs_[i - 1] +
                    c / std::pow(static_cast<double>(i), alpha);
  }
}

int64_t ZipfianGenerator::Next(std::mt19937& rng, int64_t max_value) {
  if (max_value <= 0) return 0;
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double z = dist(rng);
  // Binary search over CDF.
  int64_t low = 1, high = kCDFBuckets, mid = 1;
  int64_t zipf = 0;
  while (low <= high) {
    mid = (low + high) / 2;
    if (sum_probs_[mid] >= z && sum_probs_[mid - 1] < z) {
      zipf = mid;
      break;
    } else if (sum_probs_[mid] >= z) {
      high = mid - 1;
    } else {
      low = mid + 1;
    }
  }
  // Map bucket index [1..kCDFBuckets] to [0, max_value).
  int64_t mapped = (zipf - 1) * max_value / kCDFBuckets;
  if (mapped < 0) mapped = 0;
  if (mapped >= max_value) mapped = max_value - 1;
  return mapped;
}

// ---------------- ParsePreloadDistribution ----------------

PreloadDistribution ParsePreloadDistribution(const std::string& name) {
  std::string lower;
  lower.reserve(name.size());
  for (char c : name) lower.push_back(std::tolower(c));
  if (lower == "zipfian" || lower == "zipf") {
    return PreloadDistribution::kZipfian;
  }
  return PreloadDistribution::kUniform;
}

// ---------------- helpers ----------------

namespace {

constexpr size_t kKeySize = 128;
constexpr size_t kValueSize = 896;
constexpr int64_t kPreloadPseudoTaskSize = 100000;

// Build a 128B key for cf_idx with a numeric id, padded with '0'.
std::string BuildKey(int cf_idx, int64_t key_id) {
  std::string base = "tree_" + std::to_string(cf_idx) + ":key:" +
                     std::to_string(key_id);
  if (base.size() < kKeySize) {
    base.resize(kKeySize, '0');
  } else if (base.size() > kKeySize) {
    base.resize(kKeySize);
  }
  return base;
}

void FillRandomValue(std::string& value, std::mt19937& rng) {
  value.resize(kValueSize);
  for (size_t i = 0; i < kValueSize; ++i) {
    value[i] = static_cast<char>('a' + (rng() % 26));
  }
}

}  // namespace

// ---------------- PreloadDatabase ----------------

Status PreloadDatabase(
    rocksdb::DB* db,
    const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
    int num_trees,
    const PreloadConfig& config,
    std::vector<std::vector<std::string>>& keys_per_cf,
    std::mt19937& rng,
    std::ofstream* metrics_out) {
  if (num_trees <= 0) {
    return Status::InvalidArgument("num_trees must be > 0");
  }
  if (static_cast<int>(handles.size()) < num_trees) {
    return Status::InvalidArgument(
        "handles size smaller than num_trees");
  }
  if (keys_per_cf.size() < static_cast<size_t>(num_trees)) {
    keys_per_cf.resize(num_trees);
  }

  const int64_t per_cf_ops = config.preload_ops / num_trees;
  const std::string dist_name =
      (config.dist == PreloadDistribution::kZipfian) ? "zipfian" : "uniform";

  if (config.verbose) {
    std::cout << "=== Preload 阶段开始 ===" << std::endl;
    std::cout << "总操作数: " << config.preload_ops
              << ", 分布: " << dist_name
              << ", 每CF操作数: " << per_cf_ops << std::endl;
  }

  // PRELOAD METRICS LOGGING (可注释掉) -------------------------------
  if (metrics_out && metrics_out->is_open()) {
    *metrics_out << "# === PRELOAD PHASE START ===" << std::endl;
    *metrics_out << "# Preload 总操作数: " << config.preload_ops << std::endl;
    *metrics_out << "# Preload 分布: " << dist_name << std::endl;
    if (config.dist == PreloadDistribution::kZipfian) {
      *metrics_out << "# Zipfian alpha: " << config.zipfian_alpha << std::endl;
    }
    *metrics_out << "# 格式: 任务ID(P) | 吞吐量(ops/s) | 延迟(us) | "
                    "测量操作数 | P50 P95 P99 | CF分布"
                 << std::endl;
    metrics_out->flush();
  }
  // -----------------------------------------------------------------

  ZipfianGenerator zipf(config.zipfian_alpha);
  std::string value;
  rocksdb::WriteOptions wo;

  int64_t pseudo_task_id = 0;
  int64_t ops_in_task = 0;
  int measured_ops = 0;
  double total_latency_us = 0.0;
  std::vector<double> latency_samples;
  latency_samples.reserve(kPreloadPseudoTaskSize / 10 + 1);
  auto task_start = std::chrono::high_resolution_clock::now();

  // Track per-CF ops in the current pseudo-task for the CF distribution column.
  std::vector<int64_t> cf_ops_in_task(num_trees, 0);

  // Aggregate across all preload pseudo-tasks for a final summary.
  double agg_throughput = 0.0;
  double agg_latency_us = 0.0;
  int agg_tasks = 0;
  auto preload_start = std::chrono::high_resolution_clock::now();

  auto flush_task = [&](bool final_flush) {
    if (ops_in_task == 0) return;
    auto task_end = std::chrono::high_resolution_clock::now();
    double dur_s =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            task_end - task_start)
            .count() /
        1000.0;
    if (dur_s <= 0.0) dur_s = 1e-6;
    double throughput = static_cast<double>(ops_in_task) / dur_s;
    double mean_lat_us =
        (measured_ops > 0) ? (total_latency_us / measured_ops) : 0.0;

    double p50 = 0.0, p95 = 0.0, p99 = 0.0;
    if (!latency_samples.empty()) {
      std::sort(latency_samples.begin(), latency_samples.end());
      size_t n = latency_samples.size();
      p50 = latency_samples[n * 50 / 100];
      p95 = latency_samples[n * 95 / 100];
      p99 = latency_samples[std::min(n * 99 / 100, n - 1)];
    }

    pseudo_task_id++;
    agg_throughput += throughput;
    agg_latency_us += mean_lat_us;
    agg_tasks++;

    // PRELOAD METRICS LOGGING (可注释掉) ---------------------------
    if (metrics_out && metrics_out->is_open()) {
      *metrics_out << "P" << pseudo_task_id << " | "
                   << std::fixed << std::setprecision(2) << throughput
                   << " | " << mean_lat_us << " | " << measured_ops
                   << " | P50=" << p50 << " P95=" << p95 << " P99=" << p99
                   << " us | [";
      int64_t total_in_task = 0;
      for (auto v : cf_ops_in_task) total_in_task += v;
      if (total_in_task == 0) total_in_task = 1;
      for (int k = 0; k < num_trees; ++k) {
        double pct =
            100.0 * static_cast<double>(cf_ops_in_task[k]) / total_in_task;
        *metrics_out << "CF" << k << ":" << pct << "%";
        if (k < num_trees - 1) *metrics_out << ", ";
      }
      *metrics_out << "]" << std::endl;
      metrics_out->flush();
    }
    // -------------------------------------------------------------

    if (config.verbose && (pseudo_task_id % 10 == 0 || final_flush)) {
      std::cout << "Preload 伪任务 P" << pseudo_task_id
                << ": 吞吐量=" << std::fixed << std::setprecision(2)
                << throughput << " ops/s, 平均延迟="
                << mean_lat_us << " us" << std::endl;
    }

    // reset
    ops_in_task = 0;
    measured_ops = 0;
    total_latency_us = 0.0;
    latency_samples.clear();
    std::fill(cf_ops_in_task.begin(), cf_ops_in_task.end(), 0);
    task_start = std::chrono::high_resolution_clock::now();
  };

  // Per-CF sequential filling.
  for (int cf_idx = 0; cf_idx < num_trees; ++cf_idx) {
    rocksdb::ColumnFamilyHandle* cf_handle = handles[cf_idx];

    for (int64_t op = 0; op < per_cf_ops; ++op) {
      int64_t key_id = 0;
      if (config.dist == PreloadDistribution::kZipfian) {
        key_id = zipf.Next(rng, per_cf_ops);
      } else {
        key_id = op;  // uniform = sequential, all distinct
      }

      std::string key = BuildKey(cf_idx, key_id);
      FillRandomValue(value, rng);

      bool measure = (op % 10 == 0);
      Status s;
      if (measure) {
        auto t0 = std::chrono::high_resolution_clock::now();
        s = db->Put(wo, cf_handle, key, value);
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0)
                .count());
        total_latency_us += us;
        latency_samples.push_back(us);
        measured_ops++;
      } else {
        s = db->Put(wo, cf_handle, key, value);
      }
      if (!s.ok()) {
        std::cerr << "Preload Put 失败: " << s.ToString() << std::endl;
        return s;
      }

      // Track key in keys_per_cf with bounded random-replacement.
      if (keys_per_cf[cf_idx].size() < config.max_keys_per_cf) {
        keys_per_cf[cf_idx].push_back(key);
      } else {
        std::uniform_int_distribution<size_t> rep(
            0, config.max_keys_per_cf - 1);
        keys_per_cf[cf_idx][rep(rng)] = key;
      }

      ops_in_task++;
      cf_ops_in_task[cf_idx]++;

      if (ops_in_task >= kPreloadPseudoTaskSize) {
        flush_task(false);
      }
    }
  }

  // Flush trailing partial task.
  flush_task(true);

  auto preload_end = std::chrono::high_resolution_clock::now();
  double total_dur_s =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          preload_end - preload_start)
          .count() /
      1000.0;

  // PRELOAD METRICS LOGGING (可注释掉) -------------------------------
  if (metrics_out && metrics_out->is_open()) {
    *metrics_out << "# Preload 总耗时: " << total_dur_s << " 秒" << std::endl;
    if (agg_tasks > 0) {
      *metrics_out << "# Preload 平均吞吐量: "
                   << (agg_throughput / agg_tasks) << " ops/s" << std::endl;
      *metrics_out << "# Preload 平均延迟: "
                   << (agg_latency_us / agg_tasks) << " us" << std::endl;
    }
    for (int k = 0; k < num_trees; ++k) {
      *metrics_out << "# CF" << k << " 写入后 key 数: "
                   << keys_per_cf[k].size() << std::endl;
    }
    *metrics_out << "# === PRELOAD PHASE END ===" << std::endl;
    metrics_out->flush();
  }
  // -----------------------------------------------------------------

  if (config.verbose) {
    std::cout << "=== Preload 完成 ===" << std::endl;
    std::cout << "总耗时: " << total_dur_s << " 秒" << std::endl;
    std::cout << "总 entry 数: " << config.preload_ops << std::endl;
    if (agg_tasks > 0) {
      std::cout << "预热平均吞吐量: " << (agg_throughput / agg_tasks)
                << " ops/s" << std::endl;
      std::cout << "预热平均延迟: " << (agg_latency_us / agg_tasks) << " us"
                << std::endl;
    }
    std::cout << "每 CF key 数: [";
    for (int k = 0; k < num_trees; ++k) {
      std::cout << "CF" << k << ": " << keys_per_cf[k].size();
      if (k < num_trees - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
  }

  return Status::OK();
}

}  // namespace ROCKSDB_NAMESPACE
