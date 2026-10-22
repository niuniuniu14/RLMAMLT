// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#include "utilities/rlmamlt/workload_config.h"

#include <iostream>
#include <cmath>

namespace ROCKSDB_NAMESPACE {

// 静态成员初始化
std::map<int, WorkloadConfig> WorkloadConfigGenerator::configs_;
bool WorkloadConfigGenerator::initialized_ = false;

// WorkloadConfig方法实现
std::vector<double> WorkloadConfig::GetDistribution(double progress) const {
  // 确保progress在[0, 1]范围内
  if (progress < 0.0) progress = 0.0;
  if (progress > 1.0) progress = 1.0;
  
  // 确定当前阶段
  int current_stage = GetCurrentStage(progress);
  
  // 返回当前阶段的分布
  if (current_stage >= 0 && current_stage < static_cast<int>(stages.size())) {
    return stages[current_stage].cf_ratios;
  }
  
  // 默认返回最后一个阶段的分布
  if (!stages.empty()) {
    return stages.back().cf_ratios;
  }
  
  // 如果没有任何阶段，返回均匀分布
  std::vector<double> uniform(num_trees, 1.0 / num_trees);
  return uniform;
}

int WorkloadConfig::GetCurrentStage(double progress) const {
  // 确保progress在[0, 1]范围内
  if (progress < 0.0) progress = 0.0;
  if (progress > 1.0) progress = 1.0;
  
  // 根据阶段边界确定当前阶段
  for (size_t i = 0; i < stage_boundaries.size() - 1; ++i) {
    if (progress >= stage_boundaries[i] && progress < stage_boundaries[i + 1]) {
      return static_cast<int>(i);
    }
  }
  
  // 如果progress正好等于1.0，返回最后一个阶段
  if (progress >= 1.0 && !stage_boundaries.empty()) {
    return static_cast<int>(stage_boundaries.size() - 2);
  }
  
  return 0;
}

bool WorkloadConfig::Validate() const {
  // 检查阶段数量
  if (num_stages != static_cast<int>(stages.size())) {
    return false;
  }
  
  // 检查每个阶段的占比总和是否为1.0
  for (const auto& stage : stages) {
    double sum = 0.0;
    for (double ratio : stage.cf_ratios) {
      if (ratio < 0.0) return false;  // 占比不能为负
      sum += ratio;
    }
    // 允许小的浮点误差（1e-6）
    if (std::abs(sum - 1.0) > 1e-6) {
      return false;
    }
    // 检查CF数量是否匹配
    if (static_cast<int>(stage.cf_ratios.size()) != num_trees) {
      return false;
    }
  }
  
  return true;
}

// WorkloadConfigGenerator方法实现
void WorkloadConfigGenerator::Initialize() {
  if (initialized_) return;
  
  // ========== 2棵树配置 ==========
  WorkloadConfig config_2;
  config_2.num_trees = 2;
  config_2.num_stages = 6;
  config_2.stage_boundaries = {0.0, 1.0/6, 2.0/6, 3.0/6, 4.0/6, 5.0/6, 1.0};
  config_2.stages = {
      {{0.5, 0.5}, "阶段1: CF0 50%, CF1 50% (平衡)"},
      {{0.3, 0.7}, "阶段2: CF0 30%, CF1 70% (平缓迁移)"},
      {{0.1, 0.9}, "阶段3: CF0 10%, CF1 90% (渐进到极端)"},
      {{0.9, 0.1}, "阶段4: CF0 90%, CF1 10% (陡变反转)"},
      {{0.3, 0.7}, "阶段5: CF0 30%, CF1 70% (突兀切换)"},
      {{0.7, 0.3}, "阶段6: CF0 70%, CF1 30% (再次反转)"}
  };
  configs_[2] = config_2;
  
  // ========== 3棵树配置 ==========
  WorkloadConfig config_3;
  config_3.num_trees = 3;
  config_3.num_stages = 5;
  config_3.stage_boundaries = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
  config_3.stages = {
      {{0.80, 0.15, 0.05}, "阶段1: CF0占主导 (80%-15%-5%)"},
      {{0.50, 0.40, 0.10}, "阶段2: CF0减少, CF1增加 (50%-40%-10%)"},
      {{0.333, 0.333, 0.334}, "阶段3: 均匀分布 (33.3%-33.3%-33.4%)"},
      {{0.10, 0.40, 0.50}, "阶段4: CF2增加 (10%-40%-50%)"},
      {{0.05, 0.15, 0.80}, "阶段5: CF2占主导 (5%-15%-80%)"}
  };
  configs_[3] = config_3;
  
  // ========== 4棵树配置 ==========
  WorkloadConfig config_4;
  config_4.num_trees = 4;
  config_4.num_stages = 6;
  config_4.stage_boundaries = {0.0, 1.0/6, 2.0/6, 3.0/6, 4.0/6, 5.0/6, 1.0};
  config_4.stages = {
      {{0.25, 0.25, 0.25, 0.25}, "阶段1: 完全均衡 (25%-25%-25%-25%)"},
      {{0.15, 0.20, 0.30, 0.35}, "阶段2: 平缓迁移, 重心右移 (15%-20%-30%-35%)"},
      {{0.05, 0.05, 0.20, 0.70}, "阶段3: 渐进极端, CF3主导 (5%-5%-20%-70%)"},
      {{0.70, 0.20, 0.05, 0.05}, "阶段4: 陡变反转, CF0主导 (70%-20%-5%-5%)"},
      {{0.10, 0.40, 0.40, 0.10}, "阶段5: 突兀切换, CF1/CF2双热 (10%-40%-40%-10%)"},
      {{0.10, 0.15, 0.55, 0.20}, "阶段6: 再次反转, CF2主导 (10%-15%-55%-20%)"}
  };
  configs_[4] = config_4;

  // ========== 5棵树配置 ==========
  WorkloadConfig config_5;
  config_5.num_trees = 5;
  config_5.num_stages = 5;
  config_5.stage_boundaries = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
  config_5.stages = {
      {{0.60, 0.25, 0.10, 0.04, 0.01}, "阶段1: CF0占主导 (60%-25%-10%-4%-1%)"},
      {{0.35, 0.30, 0.20, 0.12, 0.03}, "阶段2: CF0减少, 其他CF增加 (35%-30%-20%-12%-3%)"},
      {{0.20, 0.20, 0.20, 0.20, 0.20}, "阶段3: 均匀分布 (20%-20%-20%-20%-20%)"},
      {{0.03, 0.12, 0.20, 0.30, 0.35}, "阶段4: CF4增加 (3%-12%-20%-30%-35%)"},
      {{0.01, 0.04, 0.10, 0.25, 0.60}, "阶段5: CF4占主导 (1%-4%-10%-25%-60%)"}
  };
  configs_[5] = config_5;

  // ========== 6棵树配置 ==========
  WorkloadConfig config_6;
  config_6.num_trees = 6;
  config_6.num_stages = 6;
  config_6.stage_boundaries = {0.0, 1.0/6, 2.0/6, 3.0/6, 4.0/6, 5.0/6, 1.0};
  config_6.stages = {
      {{0.17, 0.17, 0.17, 0.17, 0.16, 0.16}, "阶段1: 完全均衡 (17%-17%-17%-17%-16%-16%)"},
      {{0.10, 0.10, 0.15, 0.20, 0.20, 0.25}, "阶段2: 平缓迁移, 重心右移 (10%-10%-15%-20%-20%-25%)"},
      {{0.03, 0.05, 0.07, 0.10, 0.15, 0.60}, "阶段3: 渐进极端, CF5主导 (3%-5%-7%-10%-15%-60%)"},
      {{0.60, 0.15, 0.10, 0.07, 0.05, 0.03}, "阶段4: 陡变反转, CF0主导 (60%-15%-10%-7%-5%-3%)"},
      {{0.05, 0.10, 0.30, 0.40, 0.10, 0.05}, "阶段5: 突兀切换, CF2/CF3双热 (5%-10%-30%-40%-10%-5%)"},
      {{0.05, 0.05, 0.10, 0.30, 0.40, 0.10}, "阶段6: 再次反转, CF3/CF4双热 (5%-5%-10%-30%-40%-10%)"}
  };
  configs_[6] = config_6;

  // ========== 8棵树配置 ==========
  WorkloadConfig config_8;
  config_8.num_trees = 8;
  config_8.num_stages = 6;
  config_8.stage_boundaries = {0.0, 1.0/6, 2.0/6, 3.0/6, 4.0/6, 5.0/6, 1.0};
  config_8.stages = {
      {{0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125}, "阶段1: 完全均衡 (12.5%×8)"},
      {{0.05, 0.08, 0.10, 0.12, 0.13, 0.15, 0.17, 0.20}, "阶段2: 平缓迁移, 重心右移 (5%-8%-10%-12%-13%-15%-17%-20%)"},
      {{0.02, 0.03, 0.04, 0.05, 0.06, 0.10, 0.15, 0.55}, "阶段3: 渐进极端, CF7主导 (2%-3%-4%-5%-6%-10%-15%-55%)"},
      {{0.55, 0.15, 0.10, 0.06, 0.05, 0.04, 0.03, 0.02}, "阶段4: 陡变反转, CF0主导 (55%-15%-10%-6%-5%-4%-3%-2%)"},
      {{0.03, 0.05, 0.10, 0.30, 0.30, 0.10, 0.07, 0.05}, "阶段5: 突兀切换, CF3/CF4双热 (3%-5%-10%-30%-30%-10%-7%-5%)"},
      {{0.05, 0.05, 0.07, 0.10, 0.13, 0.20, 0.20, 0.20}, "阶段6: 再次反转, 后段三热 (5%-5%-7%-10%-13%-20%-20%-20%)"}
  };
  configs_[8] = config_8;
  
  // 验证所有配置
  for (auto& pair : configs_) {
    if (!pair.second.Validate()) {
      std::cerr << "警告: " << pair.first << "棵树的配置验证失败!" << std::endl;
    }
  }
  
  initialized_ = true;
}

WorkloadConfig WorkloadConfigGenerator::GetConfig(int num_trees) {
  Initialize();
  
  auto it = configs_.find(num_trees);
  if (it != configs_.end()) {
    return it->second;
  }
  
  // 如果不支持指定的树数量，返回默认配置（均匀分布）
  std::cerr << "警告: 不支持 " << num_trees << " 棵树，使用默认均匀分布配置" << std::endl;
  
  WorkloadConfig default_config;
  default_config.num_trees = num_trees;
  default_config.num_stages = 5;
  default_config.stage_boundaries = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0};
  
  // 创建5个阶段，每个阶段都是均匀分布
  for (int i = 0; i < 5; ++i) {
    std::vector<double> uniform_ratios(num_trees, 1.0 / num_trees);
    default_config.stages.emplace_back(uniform_ratios, 
                                       "阶段" + std::to_string(i + 1) + ": 均匀分布");
  }
  
  return default_config;
}

bool WorkloadConfigGenerator::ValidateConfig(const WorkloadConfig& config) {
  return config.Validate();
}

std::vector<int> WorkloadConfigGenerator::GetSupportedTreeCounts() {
  Initialize();
  
  std::vector<int> counts;
  for (const auto& pair : configs_) {
    counts.push_back(pair.first);
  }
  return counts;
}

bool WorkloadConfigGenerator::IsSupported(int num_trees) {
  Initialize();
  return configs_.find(num_trees) != configs_.end();
}

}  // namespace ROCKSDB_NAMESPACE








