// Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
// This source code is licensed under both the GPLv2 (found in the
// COPYING file in the root directory) and Apache 2.0 License
// (found in the LICENSE.Apache file in the root directory).

#include "utilities/rlmamlt/priority_backend.h"

#include <iomanip>
#include <ostream>
#include <string>
#include <unordered_map>

namespace ROCKSDB_NAMESPACE {

// 字段顺序: {max_write_buffer_number, level0_file_num_compaction_trigger,
//            level0_slowdown_writes_trigger, level0_stop_writes_trigger}
//
// 设计意图 (对标 Q32 讨论):
//   - 热点 CF (HIGH): 小 max_wb → 更频繁 flush, 抢更多 flush 时间片;
//                     小 l0_trig → 更频繁 compaction, 抢更多 compaction 时间片
//   - 冷 CF (LOW):    大 max_wb → 允许多攒 memtable 再 flush, 让出后台 slot;
//                     大 l0_trig → 攒更多 L0 再 compact, 让出 compaction slot
//
// 关键变更 (vs 旧值 LOW{3,4,20,36} / NORMAL{4,3,28,45} / HIGH{5,2,36,54}):
//   - 旧 NORMAL 的 l0_trig=3 过激进 (比 RocksDB 默认 4 还小), N>=4 启动时
//     compaction pool 被 L0→L1 吃满, flush 排不进去 → write stop (Q32 根因 #1)
//   - 新 NORMAL l0_trig=5 比默认宽松, 启动稳态更友好; HIGH 用 4 (= 默认),
//     只靠 max_wb 和 slowdown/stop 差异化
//   - 旧 LOW 的 max_wb=3 命中护栏 A 风险高 (3 个 immutable 就 stall)
//     新 LOW max_wb=5 给冷 CF 足够缓冲, 不会误触发 pre-flush 风暴
const TierParams kTierTable[3] = {
    /* LOW    */ {5, 6, 20, 36},
    /* NORMAL */ {4, 5, 28, 45},
    /* HIGH   */ {3, 4, 36, 54},
};

const char* TierName(Tier t) {
  switch (t) {
    case Tier::LOW:
      return "low";
    case Tier::NORMAL:
      return "normal";
    case Tier::HIGH:
      return "high";
  }
  return "?";
}

Tier TierFromWriteRatio(double r, int num_cfs) {
  // 阈值随 num_cfs 自适应 (Q32 根因 #2):
  //   均匀负载时每个 CF 的 write_ratio = 1/num_cfs, 应该稳定落在 NORMAL
  //   N=2 时等价于旧硬编码 0.35/0.65, 向后兼容
  double low_thresh = (num_cfs > 0) ? 0.7 / num_cfs : 0.35;
  if (low_thresh < 0.1) low_thresh = 0.1;
  double high_thresh = (num_cfs > 0) ? 1.3 / num_cfs : 0.65;
  if (high_thresh < 0.5) high_thresh = 0.5;
  if (r < low_thresh) return Tier::LOW;
  if (r < high_thresh) return Tier::NORMAL;
  return Tier::HIGH;
}

// 兼容签名: 旧调用点按 N=2 的阈值 (0.35/0.65)
Tier TierFromWriteRatio(double r) { return TierFromWriteRatio(r, 2); }

void PriorityBackendPolicy::ApplyInitialTierParams(ColumnFamilyOptions* cf_opt) {
  const TierParams& p = kTierTable[static_cast<int>(Tier::NORMAL)];
  cf_opt->max_write_buffer_number = p.max_write_buffer_number;
  cf_opt->level0_file_num_compaction_trigger = p.level0_file_num_compaction_trigger;
  cf_opt->level0_slowdown_writes_trigger = p.level0_slowdown_writes_trigger;
  cf_opt->level0_stop_writes_trigger = p.level0_stop_writes_trigger;
}

PriorityBackendPolicy::PriorityBackendPolicy(int num_cfs)
    : num_cfs_(num_cfs),
      current_tier_(num_cfs, Tier::NORMAL),
      pending_tier_(num_cfs, Tier::NORMAL),
      hysteresis_count_(num_cfs, 0) {}

bool PriorityBackendPolicy::EvaluateAndApplyTier(
    DB* db, const std::vector<ColumnFamilyHandle*>& handles,
    const std::vector<double>& write_ratios,
    std::set<int>* already_flushed_cfs, std::ostream* log_out) {
  static constexpr int SAFETY_MARGIN = 4;
  bool any_changed = false;

  for (int i = 0; i < num_cfs_; ++i) {
    Tier candidate = TierFromWriteRatio(write_ratios[i], num_cfs_);

    if (candidate == current_tier_[i]) {
      pending_tier_[i] = current_tier_[i];
      hysteresis_count_[i] = 0;
      continue;
    }

    if (candidate != pending_tier_[i]) {
      pending_tier_[i] = candidate;
      hysteresis_count_[i] = 1;
      continue;
    }

    hysteresis_count_[i] += 1;
    if (hysteresis_count_[i] < 2) {
      continue;
    }

    const TierParams& old_p = kTierTable[static_cast<int>(current_tier_[i])];
    const TierParams& new_p = kTierTable[static_cast<int>(candidate)];

    // 护栏 A：max_write_buffer_number 缩小 → 视需要 pre-flush
    // Q32 根因 #3 修复: fo.wait = true → false, 异步化
    //   旧版 wait=true 每轮会同步阻塞 worker, N>=4 时 "全 CF 判 LOW" 场景会
    //   顺序阻塞 N 次 flush (每次几秒), 严重拖慢主线程 (preload 期多条任务
    //   吞吐 < 20k ops/s).
    //   wait=false 把 flush 请求排进后台 pool 立即返回; max_write_buffer_number
    //   有 2-5 个 slot 冗余, 不会 stall 主线程.
    //   语义: already_flushed_cfs 从 "已完成 flush" 调整为 "已发起异步 flush
    //         请求", 对下游协作 (如 bayesian_priority 的内存侧) 效果不变.
    if (new_p.max_write_buffer_number < old_p.max_write_buffer_number) {
      bool already = (already_flushed_cfs != nullptr &&
                      already_flushed_cfs->count(i) > 0);
      if (!already) {
        uint64_t imm_count = 0;
        db->GetIntProperty(handles[i], "rocksdb.num-immutable-mem-table",
                           &imm_count);
        if (static_cast<int>(imm_count) >= new_p.max_write_buffer_number) {
          FlushOptions fo;
          fo.wait = false;
          fo.allow_write_stall = true;
          Status fs = db->Flush(fo, handles[i]);
          if (!fs.ok() && log_out) {
            *log_out << "# 警告: CF " << i << " priority 异步 pre-flush 失败: "
                     << fs.ToString() << std::endl;
          } else if (already_flushed_cfs != nullptr) {
            already_flushed_cfs->insert(i);
          }
        }
      }
    }

    // 护栏 B：L0 slowdown/stop trigger 缩小 → 安全裕度检查
    bool l0_shrink =
        (new_p.level0_slowdown_writes_trigger < old_p.level0_slowdown_writes_trigger) ||
        (new_p.level0_stop_writes_trigger < old_p.level0_stop_writes_trigger);
    if (l0_shrink) {
      uint64_t l0_files = 0;
      db->GetIntProperty(handles[i], "rocksdb.num-files-at-level0", &l0_files);
      int limit_slowdown = new_p.level0_slowdown_writes_trigger - SAFETY_MARGIN;
      int limit_stop = new_p.level0_stop_writes_trigger - SAFETY_MARGIN;
      if (static_cast<int>(l0_files) > limit_slowdown ||
          static_cast<int>(l0_files) > limit_stop) {
        if (log_out) {
          *log_out << "# CF " << i << " 档位切换 "
                   << TierName(current_tier_[i]) << " -> " << TierName(candidate)
                   << " 被 L0 安全护栏拦下 (L0 files=" << l0_files
                   << " > slowdown-margin=" << limit_slowdown
                   << "), 下轮重试" << std::endl;
        }
        continue;
      }
    }

    std::unordered_map<std::string, std::string> new_options;
    new_options["max_write_buffer_number"] =
        std::to_string(new_p.max_write_buffer_number);
    new_options["level0_file_num_compaction_trigger"] =
        std::to_string(new_p.level0_file_num_compaction_trigger);
    new_options["level0_slowdown_writes_trigger"] =
        std::to_string(new_p.level0_slowdown_writes_trigger);
    new_options["level0_stop_writes_trigger"] =
        std::to_string(new_p.level0_stop_writes_trigger);

    Status s = db->SetOptions(handles[i], new_options);
    if (!s.ok()) {
      if (log_out) {
        *log_out << "# 警告: CF " << i << " SetOptions 失败: " << s.ToString()
                 << std::endl;
      }
      continue;
    }

    if (log_out) {
      *log_out << "# CF " << i << " 档位切换 " << TierName(current_tier_[i])
               << " -> " << TierName(candidate)
               << " (write_ratio=" << std::fixed << std::setprecision(3)
               << write_ratios[i] << ", max_wb=" << new_p.max_write_buffer_number
               << ", l0_trig=" << new_p.level0_file_num_compaction_trigger
               << ", slow=" << new_p.level0_slowdown_writes_trigger
               << ", stop=" << new_p.level0_stop_writes_trigger << ")"
               << std::endl;
    }

    current_tier_[i] = candidate;
    pending_tier_[i] = candidate;
    hysteresis_count_[i] = 0;
    any_changed = true;
  }

  return any_changed;
}

void PriorityBackendPolicy::ResetHysteresis() {
  for (int i = 0; i < num_cfs_; ++i) {
    pending_tier_[i] = current_tier_[i];
    hysteresis_count_[i] = 0;
  }
}

}  // namespace ROCKSDB_NAMESPACE
