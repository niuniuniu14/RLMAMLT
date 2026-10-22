// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "rocksdb/db.h"
#include "rocksdb/rocksdb_namespace.h"
#include "rocksdb/status.h"

namespace ROCKSDB_NAMESPACE {

enum class PreloadDistribution { kUniform, kZipfian };

struct PreloadConfig {
  int64_t preload_ops = 10000000;
  PreloadDistribution dist = PreloadDistribution::kUniform;
  double zipfian_alpha = 0.99;
  size_t max_keys_per_cf = 1000000;
  bool verbose = true;
};

// Reusable Zipfian generator (CDF-based, 100001-bucket precomputed table).
// Algorithm adapted from db_stress_tool/db_stress_common.cc.
class ZipfianGenerator {
 public:
  explicit ZipfianGenerator(double alpha);
  // Returns a value in [0, max_value).
  int64_t Next(std::mt19937& rng, int64_t max_value);

 private:
  static constexpr int kCDFBuckets = 100000;
  std::vector<double> sum_probs_;  // size = kCDFBuckets + 1
};

// Parse "uniform" / "zipfian" (case-insensitive) into PreloadDistribution.
// Defaults to kUniform on unknown input.
PreloadDistribution ParsePreloadDistribution(const std::string& name);

// Run preload phase: writes preload_ops total entries (1KB each:
// 128B key padded, 896B random value) distributed across the num_trees CFs.
//
// CF handle indexing: handles[i] is the i-th CF (handles[0] = default CF).
//
// keys_per_cf is filled with the keys actually written, so subsequent
// UPDATE-style operations in the main test loop can hit them.
//
// If metrics_out is non-null, per-pseudo-task throughput / latency / P50/P95/P99
// is appended in the same format as the main test, bracketed by
// "# === PRELOAD PHASE START/END ===".
Status PreloadDatabase(
    rocksdb::DB* db,
    const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
    int num_trees,
    const PreloadConfig& config,
    std::vector<std::vector<std::string>>& keys_per_cf,
    std::mt19937& rng,
    std::ofstream* metrics_out = nullptr);

}  // namespace ROCKSDB_NAMESPACE
