// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#pragma once

#include <iosfwd>
#include <set>
#include <vector>

#include "rocksdb/db.h"
#include "rocksdb/options.h"

namespace ROCKSDB_NAMESPACE {

// 每棵树按写占比档位分配后台资源的共享策略模块。
//
// 档位与 4 个 CF 参数一一对应 (Q32 根因 #1 修复后):
//   LOW    write_ratio < 0.7/N          max_wb=5, l0_trig=6, slowdown=20, stop=36
//   NORMAL write_ratio ∈ [0.7/N, 1.3/N) max_wb=4, l0_trig=5, slowdown=28, stop=45
//   HIGH   write_ratio ≥ max(1.3/N,0.5) max_wb=3, l0_trig=4, slowdown=36, stop=54
// (阈值随 num_cfs 自适应, N=2 时等价于旧硬编码 0.35/0.65)
//
// 更新流程（EvaluateAndApplyTier）：
//   1) 从 write_ratios 计算候选档位
//   2) Hysteresis：候选与已生效档位不同且与上次 pending 一致 → count+=1
//      count >= 2 时才提交 SetOptions
//   3) 护栏 A：max_write_buffer_number 缩小时，若 imm 数 >= 新上限
//      → Flush(wait=false, allow_write_stall=true) 异步入队 flush pool
//      共享 pre-flush：若该 CF 已在 already_flushed_cfs 中，则跳过 flush；
//      若本策略额外做了 flush，则把该 CF 追加进 already_flushed_cfs
//      (Q32: wait 从 true 改成 false, 避免 worker 阻塞)
//   4) 护栏 B：L0 slowdown/stop trigger 缩小时，若 L0 文件数 > trigger - SAFETY_MARGIN
//      → 本轮跳过（不重置 hysteresis count），下一轮 sample 直接重试
//   5) 打包 4 个字段一次 SetOptions 原子提交
//
// 阶段切换调用 ResetHysteresis() 后，本次 sample 需要连续 2 次一致才切档，
// 防止阶段初期短暂中间态误切。

enum class Tier { LOW = 0, NORMAL = 1, HIGH = 2 };

struct TierParams {
  int max_write_buffer_number;
  int level0_file_num_compaction_trigger;
  int level0_slowdown_writes_trigger;
  int level0_stop_writes_trigger;
};

extern const TierParams kTierTable[3];

const char* TierName(Tier t);

// 根据 CF 的实时写占比判定档位.
// 阈值随 num_cfs 自适应 (Q32 根因 #2 修复):
//   low_thresh  = max(0.1, 0.7 / num_cfs)   均匀负载附近下沿
//   high_thresh = max(1.3 / num_cfs, 0.5)   真正热点触发点
// N=2 时等价于旧的 0.35 / 0.65; N>=4 时避免均匀负载被误判成全 LOW.
Tier TierFromWriteRatio(double r, int num_cfs);
// 兼容签名: 旧调用点默认按 N=2 的阈值 (0.35/0.65)
Tier TierFromWriteRatio(double r);

class PriorityBackendPolicy {
 public:
  explicit PriorityBackendPolicy(int num_cfs);

  // 把 NORMAL 档位的 4 个后台参数写入 cf_opt。调用方应在其内存策略设置完
  // write_buffer_size / target_file_size_base / max_bytes_for_level_base 后再调用。
  static void ApplyInitialTierParams(ColumnFamilyOptions* cf_opt);

  // 采样一次 + hysteresis + 护栏 + SetOptions。
  //   write_ratios：长度 = num_cfs，每 CF 的即时写占比（例如 workload cf_distribution）
  //   already_flushed_cfs：in-out。外部（如 bayesian 内存策略）在本轮已 flush 过的 CF；
  //                       本策略额外触发的 flush 也会追加进去。传 nullptr 等价于空集。
  //   log_out：档位切换/护栏拦截/失败信息写入的日志流。可为 nullptr。
  // 返回 true 表示至少一个 CF 成功切换了档位。
  bool EvaluateAndApplyTier(
      DB* db, const std::vector<ColumnFamilyHandle*>& handles,
      const std::vector<double>& write_ratios,
      std::set<int>* already_flushed_cfs, std::ostream* log_out);

  // 阶段切换时调用：清空 pending/count，让本次采样重新起算。current_tier 不动。
  void ResetHysteresis();

  Tier GetCurrentTier(int i) const { return current_tier_[i]; }
  int NumCfs() const { return num_cfs_; }

 private:
  int num_cfs_;
  std::vector<Tier> current_tier_;
  std::vector<Tier> pending_tier_;
  std::vector<int> hysteresis_count_;
};

}  // namespace ROCKSDB_NAMESPACE
