// PR-LSM P0 最小原型: 只实现 SplitPhase 一个原子操作, 在 example 层
// 用"多 CF + 应用层路由"模拟 sub-tree (不改 RocksDB 内核).
// 核心验证: stage 4 (陡变反转) 的 P99 延迟能否从"飙升+长尾"变成"短凹陷+快速恢复".
//
// 基础 memory allocator 用 Equal (隔离 SplitPhase 为唯一差异变量).
// 支持 3 种触发模式:
//   --trigger=none  : 不触发 SplitPhase, 作为 PR-LSM 骨架自身的 sanity baseline
//   --trigger=stage : mode A oracle - stage 边界硬触发 (upper bound)
//   --trigger=kl    : mode B - KL(写比例向量) > 阈值触发 (真实可部署)
//
// 注意: 每次 SplitPhase 会为新 phase 创建 num_trees 个新 CF, 老 CF 冻结
// (write_buffer_size=1MB), 因此活跃写入内存不会无限膨胀; 但总 memtable
// 预算会随 phase 数缓慢增长, 这是范式的固有代价 (新 phase 需要新鲜容量).

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <cstring>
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

// ============================================================
// EqualMemoryAllocation: 复用 equal_memory_allocation_example.cc L23-93 的实现
// ============================================================
class EqualMemoryAllocation {
 private:
  static constexpr size_t DB_WRITE_BUFFER_SIZE = 32ULL * 1024 * 1024;  // 16MB
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  int num_column_families_;
  size_t write_buffer_size_per_cf_;

 public:
  EqualMemoryAllocation(int num_cfs) : num_column_families_(num_cfs) {
    write_buffer_size_per_cf_ = DB_WRITE_BUFFER_SIZE / num_cfs;

    std::cout << "均匀内存分配方案 (作为 PR-LSM P0 的基础 allocator):" << std::endl;
//    std::cout << "  总DB写缓冲区大小: " << (DB_WRITE_BUFFER_SIZE / (1024 * 1024)) << "MB" << std::endl;
    std::cout << "  总DB写缓冲区大小: " << "16MB" << std::endl;
    std::cout << "  LSM树数量: " << num_cfs << std::endl;
    std::cout << "  每棵LSM树write_buffer_size: " << (DB_WRITE_BUFFER_SIZE / (2*num_cfs) /(1024 * 1024)) << "MB" << std::endl;

    for (int i = 0; i < num_cfs; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      cf_opt.write_buffer_size = write_buffer_size_per_cf_;
      cf_opt.max_write_buffer_number = 3;
      cf_opt.min_write_buffer_number_to_merge = 1;
      cf_opt.target_file_size_base = write_buffer_size_per_cf_;
      cf_opt.max_bytes_for_level_base = write_buffer_size_per_cf_ * 8;
      cf_opt.level0_file_num_compaction_trigger = 4;
      cf_opt.level0_slowdown_writes_trigger = 20;
      cf_opt.level0_stop_writes_trigger = 36;
      cf_opt.compression = rocksdb::kNoCompression;
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      cf_opt.level_compaction_dynamic_level_bytes = false;
      cf_options_.push_back(cf_opt);
    }
  }

  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int cf_index) const {
    return cf_options_[cf_index];
  }
  size_t GetWriteBufferSizePerCf() const { return write_buffer_size_per_cf_; }
};

// ============================================================
// WorkloadGenerator: 复用 equal_memory_allocation_example.cc L99-175 的实现
// (签名不改, 调用点把 handles 换成 registry.GetActiveHandles())
// ============================================================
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
      if (base.size() < 128)
        base.resize(128, '0');
      else if (base.size() > 128)
        base.resize(128);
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

// ============================================================
// PhaseTree: 一个 phase (对应 num_trees 个 CF), 是 PR-LSM 森林中的一棵子树
// ============================================================
struct PhaseTree {
  int phase_id;
  bool is_active;
  bool is_frozen;
  int64_t created_at_task;
  std::vector<double> write_ratio_at_creation;  // 用于 KL 检测器 baseline
  std::vector<rocksdb::ColumnFamilyHandle*> cf_handles;  // size == num_trees
};

// ============================================================
// PhaseRegistry: 管理 phase 森林, 提供 SplitPhase / GetActiveHandles / FanOutGet
// ============================================================
class PhaseRegistry {
 private:
  rocksdb::DB* db_;
  rocksdb::ColumnFamilyOptions cf_opts_template_;
  int num_trees_;
  std::vector<PhaseTree> phases_;
  int active_phase_id_;

 public:
  // 构造函数: 把 DB::Open 返回的 handles 包装成 phase 0
  PhaseRegistry(rocksdb::DB* db, const rocksdb::ColumnFamilyOptions& cf_opts_tpl,
                int num_trees, std::vector<rocksdb::ColumnFamilyHandle*> initial_handles)
      : db_(db), cf_opts_template_(cf_opts_tpl), num_trees_(num_trees),
        active_phase_id_(0) {
    PhaseTree p0;
    p0.phase_id = 0;
    p0.is_active = true;
    p0.is_frozen = false;
    p0.created_at_task = 0;
    p0.write_ratio_at_creation.assign(num_trees, 1.0 / num_trees);
    p0.cf_handles = std::move(initial_handles);
    phases_.push_back(std::move(p0));
  }

  // 触发 SplitPhase: 冻结当前 active phase, 创建新 phase 承接后续写入
  // 参考模式: utilities/rlmamlt/priority_backend.cc:126-138 (Flush + SetOptions)
  //          examples/column_families_example.cc:41 (CreateColumnFamily)
  rocksdb::Status SplitPhase(const std::vector<double>& current_write_ratio,
                              int64_t task_id) {
    if (active_phase_id_ < 0 ||
        active_phase_id_ >= static_cast<int>(phases_.size())) {
      return rocksdb::Status::InvalidArgument("no active phase");
    }
    PhaseTree& old_active = phases_[active_phase_id_];

    // 1. 强制 flush 老 phase 的所有 CF, 确保 memtable 落盘, 后续 SetOptions 缩内存安全
    for (auto* cf : old_active.cf_handles) {
      rocksdb::FlushOptions fo;
      fo.wait = true;
      auto s = db_->Flush(fo, cf);
      if (!s.ok()) return s;
    }

    // 2. 冻结: 把 write_buffer_size 缩到 1MB, max_write_buffer_number=2
    //    (后续路由不再写老 phase, 这只是保险)
    std::unordered_map<std::string, std::string> freeze_opts = {
        {"write_buffer_size", "1048576"},
        {"max_write_buffer_number", "2"},
    };
    for (auto* cf : old_active.cf_handles) {
      auto s = db_->SetOptions(cf, freeze_opts);
      if (!s.ok()) return s;
    }
    old_active.is_active = false;
    old_active.is_frozen = true;

    // 3. 为新 phase 创建 num_trees 个新 CF, 使用 cf_opts_template (equal 默认参数)
    int new_id = static_cast<int>(phases_.size());
    PhaseTree new_phase;
    new_phase.phase_id = new_id;
    new_phase.is_active = true;
    new_phase.is_frozen = false;
    new_phase.created_at_task = task_id;
    new_phase.write_ratio_at_creation = current_write_ratio;
    new_phase.cf_handles.reserve(num_trees_);
    for (int i = 0; i < num_trees_; ++i) {
      std::string cf_name = "phase" + std::to_string(new_id) + "_tree" + std::to_string(i);
      rocksdb::ColumnFamilyHandle* h = nullptr;
      auto s = db_->CreateColumnFamily(cf_opts_template_, cf_name, &h);
      if (!s.ok()) return s;
      new_phase.cf_handles.push_back(h);
    }

    // 4. 追加到森林, 更新 active
    phases_.push_back(std::move(new_phase));
    active_phase_id_ = new_id;
    return rocksdb::Status::OK();
  }

  const std::vector<rocksdb::ColumnFamilyHandle*>& GetActiveHandles() const {
    return phases_[active_phase_id_].cf_handles;
  }

  int ActivePhaseId() const { return active_phase_id_; }
  int NumLivePhases() const { return static_cast<int>(phases_.size()); }
  int TotalCFCount() const {
    int total = 0;
    for (const auto& p : phases_) total += static_cast<int>(p.cf_handles.size());
    return total;
  }

  // 跨 phase 读 fan-out (P0 骨架, 仅当 --read_interval > 0 时被调用)
  // 从最新 phase 向老 phase 迭代, 首个非 NotFound 返回.
  rocksdb::Status FanOutGet(int tree_id, const rocksdb::Slice& key,
                             std::string* value, int* fanout_depth) {
    if (fanout_depth) *fanout_depth = 0;
    if (tree_id < 0 || tree_id >= num_trees_) {
      return rocksdb::Status::InvalidArgument("bad tree_id");
    }
    for (int p = static_cast<int>(phases_.size()) - 1; p >= 0; --p) {
      if (fanout_depth) (*fanout_depth)++;
      auto s = db_->Get(rocksdb::ReadOptions(), phases_[p].cf_handles[tree_id],
                        key, value);
      if (s.ok()) return s;
      if (!s.IsNotFound()) return s;
    }
    return rocksdb::Status::NotFound();
  }

  // 释放所有 handle. 遵循 equal_memory_allocation_example.cc L538-540 的
  // `delete handle` 风格 (ColumnFamilyHandle 有 virtual 析构).
  void Cleanup() {
    for (auto& p : phases_) {
      for (auto* h : p.cf_handles) {
        db_->DestroyColumnFamilyHandle(h);
      }
      p.cf_handles.clear();
    }
    phases_.clear();
  }
};

// ============================================================
// KLDetector: 基于写比例向量的 KL 检测器 (Jensen-Shannon divergence)
// 触发条件: task_gap >= min_gap && JSDivergence(recent, last_split_ratio) > threshold
// ============================================================
class KLDetector {
 private:
  double threshold_bits_;
  int min_task_gap_;
  std::vector<double> last_split_ratio_;
  int64_t last_split_task_ = -1;
  bool has_baseline_ = false;

  // Jensen-Shannon divergence (对称 KL, log2 单位)
  //   JSD(P||Q) = 0.5*KL(P||M) + 0.5*KL(Q||M),  M=(P+Q)/2
  static double JSDivergence(const std::vector<double>& p, const std::vector<double>& q) {
    constexpr double eps = 1e-12;
    if (p.size() != q.size() || p.empty()) return 0.0;
    double jsd = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
      double pi = std::max(p[i], eps);
      double qi = std::max(q[i], eps);
      double mi = 0.5 * (pi + qi);
      jsd += 0.5 * pi * std::log2(pi / mi);
      jsd += 0.5 * qi * std::log2(qi / mi);
    }
    return jsd;
  }

 public:
  KLDetector(double threshold_bits, int min_task_gap)
      : threshold_bits_(threshold_bits), min_task_gap_(min_task_gap) {}

  bool ShouldSplit(const std::vector<double>& recent_ratio, int64_t task_id) {
    if (!has_baseline_) return false;
    if (last_split_task_ >= 0 && task_id - last_split_task_ < min_task_gap_) return false;
    double jsd = JSDivergence(recent_ratio, last_split_ratio_);
    return jsd > threshold_bits_;
  }

  double LastJSD(const std::vector<double>& recent_ratio) const {
    if (!has_baseline_) return 0.0;
    return JSDivergence(recent_ratio, last_split_ratio_);
  }

  // 首次调用作为初始 baseline; SplitPhase 触发后再次调用更新 baseline.
  void OnBaselineOrFired(const std::vector<double>& ratio, int64_t task_id) {
    last_split_ratio_ = ratio;
    last_split_task_ = task_id;
    has_baseline_ = true;
  }
};

// ============================================================
enum class TriggerMode { kNone, kStage, kKL };

static TriggerMode ParseTriggerMode(const std::string& s) {
  if (s == "none") return TriggerMode::kNone;
  if (s == "stage") return TriggerMode::kStage;
  if (s == "kl") return TriggerMode::kKL;
  std::cerr << "警告: 未知 --trigger 值 '" << s << "', 使用 none" << std::endl;
  return TriggerMode::kNone;
}

static const char* TriggerModeName(TriggerMode m) {
  switch (m) {
    case TriggerMode::kNone: return "none";
    case TriggerMode::kStage: return "stage";
    case TriggerMode::kKL: return "kl";
  }
  return "unknown";
}

// ============================================================
int main(int argc, char* argv[]) {
  // ---------- 参数解析 ----------
  int64_t total_ops = 1000000;
  int64_t task_size = 50000;
  int num_trees = 10;
  int64_t preload_ops = 10000000;
  std::string preload_dist = "uniform";
  double zipfian_alpha = 0.99;
  std::string trigger_str = "none";
  double kl_threshold = 0.2;
  int kl_min_gap = 10;
  int read_interval = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--total_ops" && i + 1 < argc) total_ops = std::stoll(argv[++i]);
    else if (arg == "--task_size" && i + 1 < argc) task_size = std::stoll(argv[++i]);
    else if (arg == "--num_trees" && i + 1 < argc) num_trees = std::stoi(argv[++i]);
    else if (arg == "--preload_ops" && i + 1 < argc) preload_ops = std::stoll(argv[++i]);
    else if (arg == "--preload_dist" && i + 1 < argc) preload_dist = argv[++i];
    else if (arg == "--zipfian_alpha" && i + 1 < argc) zipfian_alpha = std::stod(argv[++i]);
    else if (arg == "--trigger" && i + 1 < argc) trigger_str = argv[++i];
    else if (arg == "--kl_threshold" && i + 1 < argc) kl_threshold = std::stod(argv[++i]);
    else if (arg == "--kl_min_gap" && i + 1 < argc) kl_min_gap = std::stoi(argv[++i]);
    else if (arg == "--read_interval" && i + 1 < argc) read_interval = std::stoi(argv[++i]);
  }
  TriggerMode trigger = ParseTriggerMode(trigger_str);

  std::cout << "=== PR-LSM P0 (SplitPhase-only) 测试 ===" << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "SplitPhase 触发模式: " << TriggerModeName(trigger);
  if (trigger == TriggerMode::kKL) {
    std::cout << " (kl_threshold=" << kl_threshold << " bits, kl_min_gap=" << kl_min_gap << " tasks)";
  }
  std::cout << std::endl;
  std::cout << "读采样间隔 (read_interval): " << read_interval << (read_interval == 0 ? " (禁用)" : "") << std::endl;
  std::cout << std::endl;

  // ---------- 内存分配 & DB Options ----------
  EqualMemoryAllocation memory_allocator(num_trees);

  rocksdb::DB* db = nullptr;
  rocksdb::Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;
  options.max_background_jobs = 8;
  options.max_subcompactions = 2;
  options.use_direct_reads = true;
  options.use_direct_io_for_flush_and_compaction = true;

  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (int i = 0; i < num_trees; ++i) {
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName
                                    : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, memory_allocator.GetColumnFamilyOptions(i));
  }

  const std::string db_path = "/tmp/pr_lsm_p0_rocksdb";
  rocksdb::DestroyDB(db_path, options);

  std::vector<rocksdb::ColumnFamilyHandle*> initial_handles;
  auto s = rocksdb::DB::Open(options, db_path, cf_descriptors, &initial_handles, &db);
  if (!s.ok()) {
    std::cerr << "打开数据库失败: " << s.ToString() << std::endl;
    return 1;
  }
  std::cout << "数据库打开成功 (path=" << db_path << ")" << std::endl;

  // ---------- PhaseRegistry & KLDetector ----------
  // P0 简化: 所有新 phase 的 CF 用 tree 0 的 cf_opts (equal 参数), 不做 per-tree 差异化.
  PhaseRegistry registry(db, memory_allocator.GetColumnFamilyOptions(0),
                          num_trees, initial_handles);
  KLDetector kl_detector(kl_threshold, kl_min_gap);

  // ---------- Workload 配置 ----------
  WorkloadGenerator workload_gen(num_trees);
  ROCKSDB_NAMESPACE::WorkloadConfig workload_config =
      ROCKSDB_NAMESPACE::WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    registry.Cleanup();
    delete db;
    return 1;
  }
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages
            << "个阶段" << std::endl;

  // 阶段 insert/update 比例 (与 equal example 对齐, 全部 50/50)
  std::vector<std::pair<double, double>> stage_ratios(workload_config.num_stages, {0.5, 0.5});

  std::vector<double> stage_total_ops(workload_config.num_stages, 0.0);
  std::vector<double> stage_total_time_s(workload_config.num_stages, 0.0);
  std::vector<double> stage_p99_sum_us(workload_config.num_stages, 0.0);
  std::vector<int> stage_p99_count(workload_config.num_stages, 0);

  // ---------- 输出文件 ----------
  std::string output_dir = "performance_logs";
#ifdef _WIN32
  _mkdir(output_dir.c_str());
#else
  mkdir(output_dir.c_str(), 0755);
#endif
  auto now = std::chrono::system_clock::now();
  auto time_t_val = std::chrono::system_clock::to_time_t(now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/pr_lsm_p0_" << TriggerModeName(trigger) << "_"
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();
  std::ofstream metrics_out(metrics_file);
  if (!metrics_out.is_open()) {
    std::cerr << "警告: 无法创建性能指标文件: " << metrics_file << std::endl;
  } else {
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: pr_lsm_p0 (SplitPhase-only)" << std::endl;
    metrics_out << "# 触发模式: " << TriggerModeName(trigger) << std::endl;
    if (trigger == TriggerMode::kKL) {
      metrics_out << "# KL 阈值 (bits): " << kl_threshold << std::endl;
      metrics_out << "# KL 最小 task 间隔: " << kl_min_gap << std::endl;
    }
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << (total_ops / task_size) << std::endl;
    metrics_out << "# 读采样间隔: " << read_interval << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | P50/P95/P99 | CF分布 | active_phase | total_phases | split_fired | fanout_depth | kl_jsd" << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }

  // ---------- Preload ----------
  {
    ROCKSDB_NAMESPACE::PreloadConfig preload_cfg;
    preload_cfg.preload_ops = preload_ops;
    preload_cfg.dist = ROCKSDB_NAMESPACE::ParsePreloadDistribution(preload_dist);
    preload_cfg.zipfian_alpha = zipfian_alpha;
    preload_cfg.max_keys_per_cf = WorkloadGenerator::GetMaxKeysPerCf();
    auto preload_status = ROCKSDB_NAMESPACE::PreloadDatabase(
        db, registry.GetActiveHandles(), num_trees, preload_cfg,
        workload_gen.MutableKeysPerCf(), workload_gen.MutableRng(), &metrics_out);
    if (!preload_status.ok()) {
      std::cerr << "Preload 失败: " << preload_status.ToString() << std::endl;
      registry.Cleanup();
      delete db;
      return 1;
    }
  }

  // ---------- 主任务循环 ----------
  auto start_time = std::chrono::high_resolution_clock::now();
  int64_t ops_completed = 0;
  int64_t num_tasks = total_ops / task_size;
  int last_stage = -1;
  int64_t total_split_fired = 0;

  std::cout << "开始执行测试..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;

  for (int64_t i = 0; i < num_tasks; ++i) {
    auto task_start_time = std::chrono::high_resolution_clock::now();

    // 阶段/分布
    std::vector<double> cf_distribution = workload_gen.GetAdaptiveCFDistribution(
        ops_completed, total_ops, workload_config);
    double progress = static_cast<double>(ops_completed) / total_ops;
    int workload_stage = workload_config.GetCurrentStage(progress);

    // stage 切换日志
    bool stage_changed = false;
    if (workload_stage != last_stage && workload_stage >= 0 &&
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      stage_changed = (last_stage >= 0);  // 第一个 stage 不算切换
      last_stage = workload_stage;
    }

    // -------- SplitPhase 决策 (task-loop 顶端唯一 hook) --------
    int split_fired = 0;
    double kl_jsd_this_task = 0.0;
    if (trigger == TriggerMode::kStage) {
      if (stage_changed && i > 0) {
        auto ss = registry.SplitPhase(cf_distribution, i);
        if (!ss.ok()) {
          std::cerr << "SplitPhase 失败: " << ss.ToString() << std::endl;
        } else {
          split_fired = 1;
          total_split_fired++;
          std::cout << "  [SplitPhase-stage] task=" << i
                    << " active_phase=" << registry.ActivePhaseId()
                    << " total_phases=" << registry.NumLivePhases() << std::endl;
        }
      }
    } else if (trigger == TriggerMode::kKL) {
      kl_jsd_this_task = kl_detector.LastJSD(cf_distribution);
      if (kl_detector.ShouldSplit(cf_distribution, i)) {
        auto ss = registry.SplitPhase(cf_distribution, i);
        if (!ss.ok()) {
          std::cerr << "SplitPhase 失败: " << ss.ToString() << std::endl;
        } else {
          split_fired = 1;
          total_split_fired++;
          kl_detector.OnBaselineOrFired(cf_distribution, i);
          std::cout << "  [SplitPhase-kl] task=" << i << " jsd=" << kl_jsd_this_task
                    << " active_phase=" << registry.ActivePhaseId()
                    << " total_phases=" << registry.NumLivePhases() << std::endl;
        }
      } else if (i == 0) {
        // 首个 task: 建立 baseline (不触发)
        kl_detector.OnBaselineOrFired(cf_distribution, i);
      }
    }
    // trigger == kNone: 不触发

    // -------- 写入 task_size 次 --------
    const auto& active_handles = registry.GetActiveHandles();
    int64_t task_ops = 0;
    double total_latency = 0.0;
    int measured_ops = 0;
    std::vector<double> latency_samples;
    latency_samples.reserve(task_size / 10 + 1);

    for (int64_t j = 0; j < task_size; ++j) {
      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = workload_gen.ExecuteOperation(db, active_handles, cf_distribution,
                                           stage_ratios[workload_stage].second);
        auto op_end = std::chrono::high_resolution_clock::now();
        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
                              op_end - op_start).count();
        total_latency += op_duration;
        latency_samples.push_back(static_cast<double>(op_duration));
        measured_ops++;
      } else {
        s = workload_gen.ExecuteOperation(db, active_handles, cf_distribution,
                                           stage_ratios[workload_stage].second);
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

    // -------- 可选: 读采样 (fan-out) --------
    int fanout_depth_last = registry.NumLivePhases();  // 缺省显示当前深度
    if (read_interval > 0 && (i + 1) % read_interval == 0) {
      // 从随机 tree 挑 8 个键, 每个键做一次 FanOutGet, 记录最大 fanout_depth
      std::mt19937& rng = workload_gen.MutableRng();
      int max_depth = 0;
      for (int k = 0; k < 8; ++k) {
        std::uniform_int_distribution<int> td(0, num_trees - 1);
        int tid = td(rng);
        auto& keys = workload_gen.MutableKeysPerCf()[tid];
        if (keys.empty()) continue;
        std::uniform_int_distribution<size_t> kd(0, keys.size() - 1);
        std::string val;
        int depth = 0;
        registry.FanOutGet(tid, keys[kd(rng)], &val, &depth);
        if (depth > max_depth) max_depth = depth;
      }
      if (max_depth > 0) fanout_depth_last = max_depth;
    }

    // -------- 计算指标 --------
    auto task_end_time = std::chrono::high_resolution_clock::now();
    double task_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                              task_end_time - task_start_time).count() / 1000.0;
    double task_throughput = (task_duration > 0.0) ? (task_ops / task_duration) : 0.0;
    if (workload_stage >= 0 && workload_stage < static_cast<int>(stage_total_ops.size())) {
      stage_total_ops[workload_stage] += static_cast<double>(task_ops);
      stage_total_time_s[workload_stage] += task_duration;
    }
    double task_latency_us = (measured_ops > 0) ? (total_latency / measured_ops) : 0.0;

    double latency_p50_us = 0.0, latency_p95_us = 0.0, latency_p99_us = 0.0;
    if (!latency_samples.empty()) {
      std::sort(latency_samples.begin(), latency_samples.end());
      size_t n = latency_samples.size();
      latency_p50_us = latency_samples[n * 50 / 100];
      latency_p95_us = latency_samples[n * 95 / 100];
      latency_p99_us = latency_samples[std::min(n * 99 / 100, n - 1)];
    }
    if (workload_stage >= 0 && workload_stage < static_cast<int>(stage_p99_sum_us.size())) {
      stage_p99_sum_us[workload_stage] += latency_p99_us;
      stage_p99_count[workload_stage]++;
    }

    // -------- 写日志行 (兼容 equal 格式, 末尾追加 PR-LSM 特有列) --------
    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | "
                  << std::fixed << std::setprecision(2) << task_latency_us
                  << " | " << measured_ops
                  << " | P50=" << latency_p50_us << " P95=" << latency_p95_us
                  << " P99=" << latency_p99_us << " us"
                  << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]"
                  << " | active_phase=" << registry.ActivePhaseId()
                  << " | total_phases=" << registry.NumLivePhases()
                  << " | split_fired=" << split_fired
                  << " | fanout_depth=" << fanout_depth_last
                  << " | kl_jsd=" << std::setprecision(4) << kl_jsd_this_task
                  << std::setprecision(2)
                  << std::endl;
      metrics_out.flush();
    }

    // 简要 console 输出 (每 10 task)
    if ((i + 1) % 10 == 0) {
      std::cout << "任务 " << (i + 1) << " 吞吐=" << task_throughput
                << " P99=" << latency_p99_us << "us"
                << " active_phase=" << registry.ActivePhaseId()
                << " total_phases=" << registry.NumLivePhases() << std::endl;
    }
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  double total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                             end_time - start_time).count() / 1000.0;

  // ---------- 最终统计 ----------
  std::cout << std::endl << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
  std::cout << "SplitPhase 触发总次数: " << total_split_fired << std::endl;
  std::cout << "最终 phase 数量: " << registry.NumLivePhases() << std::endl;
  std::cout << "最终 CF 总数: " << registry.TotalCFCount() << std::endl;

  std::cout << "=== 各阶段平均吞吐量与 P99 ===" << std::endl;
  for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
    double avg_tput = (stage_total_time_s[stage_idx] > 0.0)
                          ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                          : 0.0;
    double avg_p99 = (stage_p99_count[stage_idx] > 0)
                         ? (stage_p99_sum_us[stage_idx] / stage_p99_count[stage_idx])
                         : 0.0;
    std::cout << "Stage " << (stage_idx + 1) << ": " << avg_tput << " ops/s, P99_mean="
              << avg_p99 << " us | " << workload_config.stages[stage_idx].description << std::endl;
  }

  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
    metrics_out << "# SplitPhase 触发总次数: " << total_split_fired << std::endl;
    metrics_out << "# 最终 phase 数量: " << registry.NumLivePhases() << std::endl;
    metrics_out << "# 最终 CF 总数: " << registry.TotalCFCount() << std::endl;
    metrics_out << "# === 各阶段平均吞吐量与 P99 ===" << std::endl;
    for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
      double avg_tput = (stage_total_time_s[stage_idx] > 0.0)
                            ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                            : 0.0;
      double avg_p99 = (stage_p99_count[stage_idx] > 0)
                           ? (stage_p99_sum_us[stage_idx] / stage_p99_count[stage_idx])
                           : 0.0;
      metrics_out << "# Stage " << (stage_idx + 1) << ": " << avg_tput << " ops/s, P99_mean="
                  << avg_p99 << " us | " << workload_config.stages[stage_idx].description << std::endl;
    }
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }

  // ---------- 收尾 ----------
  registry.Cleanup();
  delete db;
  return 0;
}
