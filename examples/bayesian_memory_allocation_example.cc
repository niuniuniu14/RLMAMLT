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
#include <iomanip>
#include <fstream>
#include <sstream>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <unordered_map>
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

// ============================================================================
// Thompson Sampling 内存分配（原 GP-EI 方案的重构版本）
// ----------------------------------------------------------------------------
// 相比原方案的三点变更：
//   1. GP + Expected Improvement → 候选池 Thompson Sampling
//      每个候选分配作为一个 arm，用 Normal-Normal 共轭后验采样，
//      无矩阵求逆，O(K) 决策，天然平衡探索/利用。
//   2. reward 由单任务吞吐量 → 最近 W 个任务的滑动窗口均值
//      平抑后台 flush / compaction 造成的任务级噪声。
//   3. 决策 + 落地（pre-flush + SetOptions）迁到副线程 bayesian_worker
//      主线程只负责 Put，wall-clock 阻塞降至 0；与 rlmamlt 架构对齐。
// ============================================================================
class ThompsonSamplingAllocation {
 public:
  static constexpr size_t DB_WRITE_BUFFER_SIZE = 16ULL * 1024 * 1024;  // 16MB
  static constexpr size_t MIN_WRITE_BUFFER_SIZE = 512 * 1024;          // 64KB
  // Posterior 折旧参数（改法 2）
  //   当最近 reward < grand_mean - DECAY_TRIGGER_K * grand_std 时, 判定为阶段切换
  //   触发对所有 arm 做 n *= DECAY_FACTOR / m2 *= DECAY_FACTOR, 置信度回落到初期
  //   然后进入 DECAY_COOLDOWN_CYCLES 个 cycle 的冷却期, 避免连锁触发
  static constexpr int DECAY_COOLDOWN_CYCLES = 20;
  static constexpr double DECAY_TRIGGER_K = 2.0;
  static constexpr double DECAY_FACTOR = 0.1;

  struct Arm {
    std::vector<double> allocation;
    int64_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;  // Welford 累积平方差（sample variance = m2 / (n - 1)）
  };

  ThompsonSamplingAllocation(int num_cfs)
      : num_cfs_(num_cfs), rng_(std::random_device{}()) {
    // 改法 1: arm 池上限随 num_cfs 增长, 高维 simplex 下 30 arms 严重欠采样
    max_arms_ = std::max<size_t>(30, 15 * static_cast<size_t>(num_cfs));

    InitializeUniformAllocation();
    // arm 0 = 均匀分配，作为初始 baseline
    std::vector<double> equal(num_cfs_, 1.0 / num_cfs_);
    arms_.push_back({equal, 0, 0.0, 0.0});
    current_allocation_ = equal;

    std::cout << "Thompson Sampling 内存分配方案:" << std::endl;
    std::cout << "  总DB写缓冲区大小: " << (DB_WRITE_BUFFER_SIZE / (1024 * 1024))
              << "MB" << std::endl;
    std::cout << "  LSM树数量: " << num_cfs_ << std::endl;
    std::cout << "  优化算法: Thompson Sampling (Normal-Normal 共轭)" << std::endl;
    std::cout << "  arm 池上限: " << max_arms_ << " (= max(30, 15*num_trees))" << std::endl;
    std::cout << "  先验 μ0=" << prior_mu_ << " τ0²=" << prior_tau2_
              << " σ²=" << noise_sigma2_ << std::endl;
    std::cout << "  posterior 折旧: trigger_k=" << DECAY_TRIGGER_K
              << " factor=" << DECAY_FACTOR
              << " cooldown=" << DECAY_COOLDOWN_CYCLES << " cycles" << std::endl;
  }

  void InitializeUniformAllocation() {
    cf_options_.clear();
    size_t wb = DB_WRITE_BUFFER_SIZE / num_cfs_;
    for (int i = 0; i < num_cfs_; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      cf_opt.write_buffer_size = wb;
      cf_opt.max_write_buffer_number = 3;
      cf_opt.min_write_buffer_number_to_merge = 1;
      cf_opt.target_file_size_base = wb;
      cf_opt.max_bytes_for_level_base = wb * 8;
      cf_opt.level0_file_num_compaction_trigger = 4;
      cf_opt.level0_slowdown_writes_trigger = 20;
      cf_opt.level0_stop_writes_trigger = 36;
      cf_opt.compression = rocksdb::kNoCompression;
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      cf_opt.level_compaction_dynamic_level_bytes = false;
      cf_options_.push_back(cf_opt);
    }
  }

  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int i) const {
    return cf_options_[i];
  }

  // Welford 在线更新 arm 的 (n, mean, m2)，并同步 empirical-Bayes 先验
  // 返回: 本次调用是否触发了 posterior 折旧（改法 2）
  bool UpdateArm(int idx, double reward) {
    Arm& a = arms_[idx];
    a.n++;
    double delta = reward - a.mean;
    a.mean += delta / a.n;
    double delta2 = reward - a.mean;
    a.m2 += delta * delta2;

    // 全局 reward 统计（Welford）
    reward_count_++;
    double gd = reward - reward_grand_mean_;
    reward_grand_mean_ += gd / reward_count_;
    double gd2 = reward - reward_grand_mean_;
    reward_grand_m2_ += gd * gd2;

    // Empirical Bayes：让先验跟随实际观测尺度
    //   prior_mu    = 观测全局均值
    //   prior_tau²  = max(观测全局方差, (0.25*grand_mean)²)
    //   noise_sigma²= (0.3*grand_mean)²，代表任务级 ±30% 的抖动
    // 这样新加的 arm（n=0）先验足够宽，能与已探索 arm 公平竞争。
    if (reward_grand_mean_ > 1e-6) {
      prior_mu_ = reward_grand_mean_;
      double grand_var =
          (reward_count_ >= 2) ? (reward_grand_m2_ / (reward_count_ - 1)) : 0.0;
      double floor_tau =
          (reward_grand_mean_ * 0.25) * (reward_grand_mean_ * 0.25);
      prior_tau2_ = std::max(grand_var, floor_tau);
      double sigma = reward_grand_mean_ * 0.30;
      noise_sigma2_ = std::max(sigma * sigma, 1.0);
    }

    // 改法 2: posterior 折旧 (阶段切换检测)
    //   足够样本 (>=3) 且 过了冷却期 且 当前 reward 比历史均值低 K 倍标准差
    //     → 判定为阶段切换, 把所有 arm 的 n/m2 乘 DECAY_FACTOR
    //     mean 保留 (保留最佳估计), 只降 n → posterior 方差扩大 → 回到探索模式
    //   TS 会很快从松开的 posterior 里重新挑选, 不再被老 arm 的 "过度自信" 卡住
    bool triggered_decay = false;
    if (decay_cooldown_ > 0) {
      decay_cooldown_--;
    } else if (reward_count_ >= 3 && reward_grand_mean_ > 1e-6) {
      double grand_std = std::sqrt(prior_tau2_);
      if (reward < reward_grand_mean_ - DECAY_TRIGGER_K * grand_std) {
        for (auto& ar : arms_) {
          ar.n = static_cast<int64_t>(ar.n * DECAY_FACTOR);
          ar.m2 *= DECAY_FACTOR;
          // ar.mean 不动, 保留最佳估计
        }
        decay_cooldown_ = DECAY_COOLDOWN_CYCLES;
        triggered_decay = true;
      }
    }
    return triggered_decay;
  }

  // Normal-Normal 共轭后验采样：θ ~ N(mu_post, var_post)
  // 未观测的 arm 会落回先验 N(μ0, τ0²)，天然大方差 → 探索
  double SampleArm(const Arm& a) {
    double post_precision = 1.0 / prior_tau2_ + a.n / noise_sigma2_;
    double post_mean =
        (prior_mu_ / prior_tau2_ + a.n * a.mean / noise_sigma2_) / post_precision;
    double post_var = 1.0 / post_precision;
    std::normal_distribution<double> nd(post_mean, std::sqrt(post_var));
    return nd(rng_);
  }

  // Thompson Sampling：对池中每个 arm 抽一次 posterior，选 argmax
  int PickArmByTS() {
    int best = 0;
    double best_theta = -1e18;
    for (size_t i = 0; i < arms_.size(); ++i) {
      double theta = SampleArm(arms_[i]);
      if (theta > best_theta) {
        best_theta = theta;
        best = static_cast<int>(i);
      }
    }
    return best;
  }

  // 是否新增探索 arm
  //   arm 池 < 5 → 每周期强制新增（快速多元化种子池）
  //   arm 池 ≥ 5 且未达上限 → 10% 概率新增
  bool ShouldAddNewArm() {
    if (arms_.size() >= max_arms_) return false;
    if (arms_.size() < 5) return true;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    return u(rng_) < 0.10;
  }

  int AddNewDirichletArm() {
    std::vector<double> alloc = GenerateDirichletAllocation();
    arms_.push_back({alloc, 0, 0.0, 0.0});
    return static_cast<int>(arms_.size() - 1);
  }

  // 多策略 Dirichlet 抽样，产出候选分配
  //   策略 0-3: 原始 Dirichlet 变体 (gamma / lognormal / u²)
  //   策略 4-6: 改法 1 新增, 显式 k-hot pattern (k=1/2/3 个 CF 主导)
  //            对应真实 workload 的 "single-dominant / dual-hot / three-hot" 阶段
  std::vector<double> GenerateDirichletAllocation() {
    std::vector<double> allocation(num_cfs_);
    double sum = 0.0;
    std::uniform_int_distribution<int> strategy_dist(0, 6);
    int strategy = strategy_dist(rng_);

    switch (strategy) {
      case 0: {
        std::gamma_distribution<double> gd(1.0, 1.0);
        for (int i = 0; i < num_cfs_; ++i) { allocation[i] = gd(rng_); sum += allocation[i]; }
        break;
      }
      case 1: {
        std::gamma_distribution<double> gd(0.5, 1.0);
        for (int i = 0; i < num_cfs_; ++i) { allocation[i] = gd(rng_); sum += allocation[i]; }
        break;
      }
      case 2: {
        std::lognormal_distribution<double> ld(0.0, 1.0);
        for (int i = 0; i < num_cfs_; ++i) { allocation[i] = ld(rng_); sum += allocation[i]; }
        break;
      }
      case 3: {
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        for (int i = 0; i < num_cfs_; ++i) {
          double u = ud(rng_);
          allocation[i] = std::pow(u, 2.0);
          sum += allocation[i];
        }
        break;
      }
      case 4:
      case 5:
      case 6: {
        // k-hot: k 个 CF 占大头 (总占比 60-85%), 其余 CF 均分剩余
        //   k=1 (strategy 4): 匹配 "single-CF 主导" 阶段 (如 stage 3/4)
        //   k=2 (strategy 5): 匹配 "double-hot" 阶段 (如 stage 5)
        //   k=3 (strategy 6): 匹配 "triple-hot" 阶段 (如 stage 6)
        int k = (strategy - 4) + 1;
        if (k > num_cfs_) k = num_cfs_;
        // 热点 CF 的总占比: 均匀抽 [0.6, 0.85]
        std::uniform_real_distribution<double> hot_mass_dist(0.60, 0.85);
        double hot_mass = hot_mass_dist(rng_);
        // 随机选 k 个 CF 做热点
        std::vector<int> idxs(num_cfs_);
        for (int i = 0; i < num_cfs_; ++i) idxs[i] = i;
        std::shuffle(idxs.begin(), idxs.end(), rng_);
        // 在 k 个热点 CF 之间做 symmetric Dirichlet
        std::gamma_distribution<double> hot_gd(2.0, 1.0);
        std::vector<double> hot_weights(k);
        double hot_sum = 0.0;
        for (int i = 0; i < k; ++i) { hot_weights[i] = hot_gd(rng_); hot_sum += hot_weights[i]; }
        for (int i = 0; i < k; ++i) hot_weights[i] = hot_mass * hot_weights[i] / hot_sum;
        // 冷 CF 均分剩余
        double cold_mass = 1.0 - hot_mass;
        int cold_count = num_cfs_ - k;
        double cold_per = (cold_count > 0) ? (cold_mass / cold_count) : 0.0;
        std::fill(allocation.begin(), allocation.end(), cold_per);
        for (int i = 0; i < k; ++i) allocation[idxs[i]] = hot_weights[i];
        sum = 1.0;  // 已经归一化, 跳过下面的归一化但保持代码路径
        break;
      }
    }

    if (sum > 1e-10) {
      for (int i = 0; i < num_cfs_; ++i) {
        allocation[i] /= sum;
        if (allocation[i] < 1e-6) allocation[i] = 1e-6;
      }
      sum = 0.0;
      for (int i = 0; i < num_cfs_; ++i) sum += allocation[i];
      for (int i = 0; i < num_cfs_; ++i) allocation[i] /= sum;
    } else {
      double u = 1.0 / num_cfs_;
      std::fill(allocation.begin(), allocation.end(), u);
    }
    return allocation;
  }

  const std::vector<double>& GetArmAllocation(int idx) const {
    return arms_[idx].allocation;
  }

  size_t NumArms() const { return arms_.size(); }

  // 主线程读取当前生效分配（受 alloc_mu_ 保护）
  std::vector<double> SnapshotCurrentAllocation() const {
    std::lock_guard<std::mutex> lock(alloc_mu_);
    return current_allocation_;
  }

  // 由 worker 调用：pre-flush + SetOptions 一整套
  //   建议 (c): wait=false 异步并发 flush, SetOptions 不等 flush 完成立即发
  //   语义澄清:
  //     - RocksDB SetOptions 改 write_buffer_size 本身不强制切 memtable;
  //       现有 active memtable 继续用, 下次 Put 让它超新阈值时才翻 immutable
  //     - wait=false Flush 把当前 memtable 排队到 flush thread pool, 不阻塞 worker
  //     - max_write_buffer_number=3 → 新 Put 还有 2 个 slot, 主线程不会 stall
  //   原本 wait=true 顺序版本每 cycle apply_ms = 5-50s (6-8 树), 改成异步后 apply_ms
  //   应降到 ms 级 (仅 SetOptions 本身的 options manager 锁开销 + 入队)
  void ApplyAllocationToDB(rocksdb::DB* db,
                           const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
                           const std::vector<double>& allocation,
                           std::ostream* log) {
    int shrink_count = 0;
    for (int k = 0; k < num_cfs_; ++k) {
      size_t new_wb = static_cast<size_t>(allocation[k] * DB_WRITE_BUFFER_SIZE);
      new_wb = std::max(MIN_WRITE_BUFFER_SIZE, new_wb);
      new_wb = std::min(DB_WRITE_BUFFER_SIZE, new_wb);

      uint64_t cur_size = 0;
      db->GetIntProperty(handles[k], "rocksdb.cur-size-active-mem-table", &cur_size);
      if (cur_size > new_wb) {
        // 异步 flush: 不等, 不阻塞 worker, 多个 CF 的 flush 并发入 thread pool
        rocksdb::FlushOptions fo;
        fo.wait = false;
        fo.allow_write_stall = true;
        rocksdb::Status fs = db->Flush(fo, handles[k]);
        if (!fs.ok() && log) {
          (*log) << "# [worker] 警告: 异步 flush CF " << k << " 失败: "
                 << fs.ToString() << std::endl;
        }
        shrink_count++;
      }

      // 立即 SetOptions, 不等 flush 完成
      // 下一次 Put 让 memtable 超新阈值时, RocksDB 自然切 immutable (由 async flush 处理)
      std::unordered_map<std::string, std::string> opts;
      opts["write_buffer_size"] = std::to_string(new_wb);
      opts["target_file_size_base"] = std::to_string(new_wb);
      opts["max_bytes_for_level_base"] = std::to_string(new_wb * 8);
      rocksdb::Status os = db->SetOptions(handles[k], opts);
      if (!os.ok() && log) {
        (*log) << "# [worker] 警告: SetOptions CF " << k << " 失败: "
               << os.ToString() << std::endl;
      }
    }
    if (log && shrink_count > 0) {
      (*log) << "# [worker] async flush 发起 " << shrink_count << " 个 CF" << std::endl;
    }
    {
      std::lock_guard<std::mutex> lock(alloc_mu_);
      current_allocation_ = allocation;
    }
  }

  std::string FormatAllocation(const std::vector<double>& a) const {
    std::stringstream ss;
    ss << "[";
    for (int k = 0; k < num_cfs_; ++k) {
      ss << "CF" << k << ":" << std::fixed << std::setprecision(1)
         << (a[k] * 100) << "%";
      if (k < num_cfs_ - 1) ss << ", ";
    }
    ss << "]";
    return ss.str();
  }

  std::string GetArmDebug(int idx) const {
    const Arm& a = arms_[idx];
    double var = (a.n >= 2) ? (a.m2 / (a.n - 1)) : 0.0;
    std::stringstream ss;
    ss << "arm[" << idx << "] n=" << a.n
       << " mean=" << std::fixed << std::setprecision(1) << a.mean
       << " std=" << std::sqrt(var);
    return ss.str();
  }

 private:
  int num_cfs_;
  size_t max_arms_;  // 改法 1: 随 num_cfs 增长的 arm 池上限
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  std::vector<Arm> arms_;
  std::vector<double> current_allocation_;
  mutable std::mutex alloc_mu_;
  std::mt19937 rng_;

  // TS 先验超参：由 empirical Bayes 在 UpdateArm 中动态更新
  //   初值仅在完全无观测时使用；一旦有 reward 立即被覆盖
  double prior_mu_ = 3000.0;
  double prior_tau2_ = 4.0e6;
  double noise_sigma2_ = 1.0e6;

  // 全局 reward 统计（Welford），用于 empirical Bayes 更新上面三个超参
  int64_t reward_count_ = 0;
  double reward_grand_mean_ = 0.0;
  double reward_grand_m2_ = 0.0;

  // 改法 2: posterior 折旧冷却期 (当前剩余不能触发的 cycle 数)
  int decay_cooldown_ = 0;
};

// ============================================================================
// 主/副线程之间共享的滑动窗口 + 决策同步状态
// ----------------------------------------------------------------------------
// 主线程：每个 task 完成后追加吞吐量到 throughput_window，满 window_size 时通知
//         worker；同时读 arm_active，若为 false 则暂不入窗（allocation 切换中）
// worker： cv.wait 直到 window 满 → 取出快照并清空 → 更新 posterior → 决策 →
//         apply → 重置 arm_active=true 让主线程继续入窗
// ============================================================================
struct WorkerSharedState {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<double> throughput_window;
  size_t window_size = 5;
  int current_arm_idx = 0;   // 当前生效 arm；worker 决策后更新
  bool arm_active = true;    // false = 决策/apply 期间不入窗，避免污染新 arm 的窗口
  bool shutdown = false;

  // 统计（无锁读，仅用于日志）
  std::atomic<int> cycles_completed{0};
  std::atomic<double> last_reward{0.0};
  std::atomic<int> last_arm{0};
};

void BayesianWorkerLoop(rocksdb::DB* db,
                        std::vector<rocksdb::ColumnFamilyHandle*>* handles,
                        ThompsonSamplingAllocation* alloc,
                        WorkerSharedState* ws,
                        std::ofstream* log) {
  while (true) {
    int arm_idx;
    std::vector<double> window_snapshot;
    {
      std::unique_lock<std::mutex> lock(ws->mu);
      ws->cv.wait(lock, [ws] {
        return ws->shutdown ||
               (ws->arm_active && ws->throughput_window.size() >= ws->window_size);
      });
      if (ws->shutdown) return;
      window_snapshot.assign(ws->throughput_window.begin(),
                             ws->throughput_window.end());
      arm_idx = ws->current_arm_idx;
      ws->throughput_window.clear();
      ws->arm_active = false;  // apply 期间主线程不入窗
    }

    // 1) 滑动窗口平滑 reward
    double reward = 0.0;
    for (double x : window_snapshot) reward += x;
    reward /= window_snapshot.size();

    // 2) 更新该 arm 后验 (返回值: 是否触发了阶段切换折旧)
    bool decay_fired = alloc->UpdateArm(arm_idx, reward);
    ws->last_reward.store(reward);
    ws->last_arm.store(arm_idx);

    // 3) 决策：可能先加新 arm，再统一走 TS 从整个池挑
    bool added_new = false;
    if (alloc->ShouldAddNewArm()) {
      alloc->AddNewDirichletArm();
      added_new = true;
    }
    int next_arm = alloc->PickArmByTS();
    const auto& next_alloc = alloc->GetArmAllocation(next_arm);

    // 4) 落地：pre-flush + SetOptions（主线程不阻塞）
    auto apply_start = std::chrono::high_resolution_clock::now();
    alloc->ApplyAllocationToDB(db, *handles, next_alloc, log);
    auto apply_end = std::chrono::high_resolution_clock::now();
    auto apply_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        apply_end - apply_start)
                        .count();

    int cyc = ws->cycles_completed.fetch_add(1) + 1;

    if (log && log->is_open()) {
      (*log) << "# [worker cycle=" << cyc
             << " prev_arm=" << arm_idx
             << " smoothed_reward=" << std::fixed << std::setprecision(1) << reward
             << " next_arm=" << next_arm
             << (added_new ? " (new_dirichlet)" : "")
             << (decay_fired ? " [POSTERIOR_DECAY]" : "")
             << " pool=" << alloc->NumArms()
             << " apply_ms=" << apply_ms
             << " " << alloc->FormatAllocation(next_alloc)
             << "]" << std::endl;
      log->flush();
    }
    std::cout << "=== bayesian_worker cycle=" << cyc
              << " prev_arm=" << arm_idx << " r=" << std::fixed
              << std::setprecision(1) << reward
              << " next_arm=" << next_arm << " pool=" << alloc->NumArms()
              << " apply_ms=" << apply_ms
              << (decay_fired ? " [POSTERIOR_DECAY]" : "") << std::endl;

    // 5) 让主线程重新开始入窗
    {
      std::lock_guard<std::mutex> lock(ws->mu);
      ws->current_arm_idx = next_arm;
      ws->arm_active = true;
    }
  }
}

// ============================================================================
// 工作负载生成器（保持与其它 example 一致）
// ============================================================================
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

  WorkloadGenerator(int num_trees)
      : num_trees_(num_trees), rng_(std::random_device{}()) {
    keys_per_cf_.resize(num_trees);
  }

  std::vector<double> GetAdaptiveCFDistribution(int64_t ops_completed,
                                                int64_t total_ops,
                                                const rocksdb::WorkloadConfig& config) {
    double progress = static_cast<double>(ops_completed) / total_ops;
    return config.GetDistribution(progress);
  }

  rocksdb::Status ExecuteOperation(
      rocksdb::DB* db,
      const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
      const std::vector<double>& cf_distribution, double update_ratio) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double random_val = dist(rng_);
    double cumulative = 0.0;
    int cf_idx = 0;
    for (int i = 0; i < num_trees_; ++i) {
      cumulative += cf_distribution[i];
      if (random_val < cumulative) { cf_idx = i; break; }
    }
    rocksdb::ColumnFamilyHandle* cf_handle = handles[cf_idx];

    bool is_update = (dist(rng_) < update_ratio) && !keys_per_cf_[cf_idx].empty();
    std::string key, value;
    if (is_update) {
      std::uniform_int_distribution<int> key_dist(0, keys_per_cf_[cf_idx].size() - 1);
      key = keys_per_cf_[cf_idx][key_dist(rng_)];
    } else {
      std::string base = "tree_" + std::to_string(cf_idx) + ":key:" +
                         std::to_string(rng_() % 1000000000);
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
    for (int i = 0; i < 896; ++i) value[i] = 'a' + (rng_() % 26);
    return db->Put(rocksdb::WriteOptions(), cf_handle, key, value);
  }
};

int main(int argc, char* argv[]) {
  int64_t total_ops = 1000000;
  int64_t task_size = 50000;
  int num_trees = 10;
  int reward_window = 5;                     // 新参数：滑动窗口大小 W
  int64_t preload_ops = 10000000;
  std::string preload_dist = "uniform";
  double zipfian_alpha = 0.99;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--total_ops" && i + 1 < argc) total_ops = std::stoll(argv[++i]);
    else if (arg == "--task_size" && i + 1 < argc) task_size = std::stoll(argv[++i]);
    else if (arg == "--num_trees" && i + 1 < argc) num_trees = std::stoi(argv[++i]);
    else if ((arg == "--reward_window" || arg == "--opt_interval") && i + 1 < argc)
      reward_window = std::stoi(argv[++i]);
    else if (arg == "--preload_ops" && i + 1 < argc) preload_ops = std::stoll(argv[++i]);
    else if (arg == "--preload_dist" && i + 1 < argc) preload_dist = argv[++i];
    else if (arg == "--zipfian_alpha" && i + 1 < argc) zipfian_alpha = std::stod(argv[++i]);
  }
  if (reward_window < 1) reward_window = 1;
  if (reward_window > 50) reward_window = 50;

  std::cout << "=== Bayesian (Thompson Sampling + 滑窗 + worker) 方案测试 ==="
            << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "reward 滑动窗口 W: " << reward_window << " tasks" << std::endl;
  std::cout << std::endl;

  ThompsonSamplingAllocation memory_allocator(num_trees);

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
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName
                                   : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, memory_allocator.GetColumnFamilyOptions(i));
  }

  const std::string db_path = "/tmp/bayesian_ts_rocksdb";
  rocksdb::DestroyDB(db_path, options);
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status s = rocksdb::DB::Open(options, db_path, cf_descriptors, &handles, &db);
  if (!s.ok()) {
    std::cerr << "打开数据库失败: " << s.ToString() << std::endl;
    return 1;
  }
  std::cout << "数据库打开成功: " << db_path << std::endl;

  WorkloadGenerator workload_gen(num_trees);

  std::vector<std::pair<double, double>> stage_ratios(10, {0.5, 0.5});

  rocksdb::WorkloadConfig workload_config =
      rocksdb::WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  std::cout << "工作负载配置: " << num_trees << "棵树, "
            << workload_config.num_stages << "个阶段" << std::endl;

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
  filename_ss << output_dir << "/bayesian_ts_"
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S")
              << ".txt";
  std::string metrics_file = filename_ss.str();

  std::ofstream metrics_out(metrics_file);
  if (metrics_out.is_open()) {
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: bayesian_ts" << std::endl;
    metrics_out << "# 优化算法: Thompson Sampling (Normal-Normal 共轭)" << std::endl;
    metrics_out << "# reward 滑动窗口 W: " << reward_window << " tasks" << std::endl;
    metrics_out << "# 决策/落地: 副线程 bayesian_worker" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << (total_ops / task_size) << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布"
                << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }

  // Preload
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

  // 启动副线程 bayesian_worker
  WorkerSharedState ws;
  ws.window_size = static_cast<size_t>(reward_window);
  ws.current_arm_idx = 0;
  ws.arm_active = true;
  std::thread worker(BayesianWorkerLoop, db, &handles, &memory_allocator, &ws,
                     &metrics_out);

  auto start_time = std::chrono::high_resolution_clock::now();
  int64_t ops_completed = 0;
  int64_t num_tasks = total_ops / task_size;

  static int last_stage = -1;
  int batch_size = 10;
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
    if (workload_stage != last_stage && workload_stage >= 0 &&
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description
                << " ===" << std::endl;
      last_stage = workload_stage;
    }

    int64_t task_ops = 0;
    double total_latency = 0.0;
    int measured_ops = 0;
    std::vector<double> latency_samples;
    latency_samples.reserve(task_size / 10 + 1);

    for (int64_t j = 0; j < task_size; ++j) {
      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution,
                                           stage_ratios[current_stage].second);
        auto op_end = std::chrono::high_resolution_clock::now();
        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
                               op_end - op_start).count();
        total_latency += op_duration;
        latency_samples.push_back(static_cast<double>(op_duration));
        measured_ops++;
      } else {
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution,
                                           stage_ratios[current_stage].second);
      }
      if (!s.ok()) {
        std::cerr << "操作失败: " << s.ToString() << std::endl;
        break;
      }
      task_ops++;
      ops_completed++;
      if (ops_completed % 1000000 == 0) {
        std::cout << "已完成 " << ops_completed << "/" << total_ops << " 操作"
                  << std::endl;
      }
    }

    auto task_end_time = std::chrono::high_resolution_clock::now();
    auto task_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                             task_end_time - task_start_time).count() / 1000.0;
    double task_throughput = task_ops / task_duration;
    if (workload_stage >= 0 &&
        workload_stage < static_cast<int>(stage_total_ops.size())) {
      stage_total_ops[workload_stage] += static_cast<double>(task_ops);
      stage_total_time_s[workload_stage] += task_duration;
    }
    double task_latency_us =
        (measured_ops > 0) ? (total_latency / measured_ops) : 0.0;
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
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed
                  << std::setprecision(2) << task_latency_us
                  << " | " << measured_ops
                  << " | P50=" << std::setprecision(2) << latency_p50_us
                  << " P95=" << latency_p95_us << " P99=" << latency_p99_us
                  << " us"
                  << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]" << std::endl;
      metrics_out.flush();
    }

    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;
    batch_count++;

    // 主线程唯一的"决策相关"动作：入窗 + 通知
    {
      std::lock_guard<std::mutex> lock(ws.mu);
      if (ws.arm_active) {
        ws.throughput_window.push_back(task_throughput);
        if (ws.throughput_window.size() >= ws.window_size) {
          ws.cv.notify_one();
        }
      }
      // 若 arm_active=false（worker 正在 apply），本任务的吞吐量不入窗，
      // 因为它是"旧 arm 结尾 + 新 arm 开头"的过渡态，不干净。
    }

    if ((i + 1) % batch_size == 0) {
      double avg_throughput = batch_total_throughput / batch_count;
      double avg_latency = batch_total_latency / batch_count;

      std::cout << "任务 " << (i + 1) << " 性能: 吞吐=" << task_throughput
                << " ops/s, 延迟=" << std::fixed << std::setprecision(2)
                << task_latency_us << " us, 测量数=" << measured_ops
                << ", worker cycles=" << ws.cycles_completed.load()
                << ", arm 池=" << memory_allocator.NumArms()
                << ", 当前 arm=" << ws.current_arm_idx << std::endl;

      std::vector<double> cur = memory_allocator.SnapshotCurrentAllocation();
      std::cout << "  当前内存分配: "
                << memory_allocator.FormatAllocation(cur) << std::endl;
      std::cout << "  批次平均 (任务 " << (i + 1 - batch_count + 1) << "-"
                << (i + 1) << "): 平均吞吐=" << avg_throughput
                << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4)
                << avg_latency << " ms" << std::endl;

      if (metrics_out.is_open()) {
        metrics_out << "# 批次平均 (任务 " << (i + 1 - batch_count + 1) << "-"
                    << (i + 1) << "): 平均吞吐量=" << avg_throughput
                    << " ops/s, 平均延迟=" << std::fixed << std::setprecision(2)
                    << (avg_latency * 1000.0) << " us" << std::endl;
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

  // 停 worker
  {
    std::lock_guard<std::mutex> lock(ws.mu);
    ws.shutdown = true;
  }
  ws.cv.notify_all();
  worker.join();

  std::cout << std::endl;
  std::cout << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "平均吞吐量: " << (total_ops / total_duration) << " ops/s"
            << std::endl;
  std::cout << "worker 决策周期数: " << ws.cycles_completed.load() << std::endl;
  std::cout << "最终 arm 池大小: " << memory_allocator.NumArms() << std::endl;

  std::cout << "=== 各阶段平均吞吐量 ===" << std::endl;
  for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
    double avg = (stage_total_time_s[stage_idx] > 0.0)
                     ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
                     : 0.0;
    std::cout << "Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
              << workload_config.stages[stage_idx].description << std::endl;
  }

  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << (total_ops / total_duration) << " ops/s"
                << std::endl;
    metrics_out << "# worker 决策周期数: " << ws.cycles_completed.load()
                << std::endl;
    metrics_out << "# 最终 arm 池大小: " << memory_allocator.NumArms() << std::endl;
    metrics_out << "# === 各 arm 后验摘要 ===" << std::endl;
    for (size_t i = 0; i < memory_allocator.NumArms(); ++i) {
      metrics_out << "# " << memory_allocator.GetArmDebug(static_cast<int>(i))
                  << " alloc="
                  << memory_allocator.FormatAllocation(
                         memory_allocator.GetArmAllocation(static_cast<int>(i)))
                  << std::endl;
    }
    metrics_out << "# === 各阶段平均吞吐量 ===" << std::endl;
    for (int stage_idx = 0; stage_idx < workload_config.num_stages; ++stage_idx) {
      double avg =
          (stage_total_time_s[stage_idx] > 0.0)
              ? (stage_total_ops[stage_idx] / stage_total_time_s[stage_idx])
              : 0.0;
      metrics_out << "# Stage " << (stage_idx + 1) << ": " << avg << " ops/s | "
                  << workload_config.stages[stage_idx].description << std::endl;
    }
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }

  for (auto* handle : handles) delete handle;
  delete db;
  return 0;
}
