// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <vector>
#include <string>
#include <map>

#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE {

// 工作负载阶段配置
struct WorkloadStage {
  std::vector<double> cf_ratios;  // 每个CF的写操作占比
  std::string description;        // 阶段描述
  
  WorkloadStage() = default;
  WorkloadStage(const std::vector<double>& ratios, const std::string& desc)
      : cf_ratios(ratios), description(desc) {}
};

// 工作负载配置
struct WorkloadConfig {
  int num_trees;                      // 树数量
  int num_stages;                     // 阶段数量（固定为5）
  std::vector<WorkloadStage> stages;  // 各阶段的配置
  std::vector<double> stage_boundaries;  // 阶段边界 [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
  
  // 根据进度获取当前阶段的CF分布
  std::vector<double> GetDistribution(double progress) const;
  
  // 获取当前阶段编号（0-based）
  int GetCurrentStage(double progress) const;
  
  // 验证配置有效性（总和为1.0）
  bool Validate() const;
};

// 工作负载配置生成器
class WorkloadConfigGenerator {
public:
  // 获取指定树数量的配置
  // 支持2、3、4、5棵树
  static WorkloadConfig GetConfig(int num_trees);
  
  // 验证配置有效性
  static bool ValidateConfig(const WorkloadConfig& config);
  
  // 获取所有支持的树数量
  static std::vector<int> GetSupportedTreeCounts();
  
  // 检查是否支持指定的树数量
  static bool IsSupported(int num_trees);

private:
  // 初始化所有预定义配置
  static void Initialize();
  
  // 配置表
  static std::map<int, WorkloadConfig> configs_;
  static bool initialized_;
};

}  // namespace ROCKSDB_NAMESPACE


