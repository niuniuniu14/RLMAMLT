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
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "rocksdb/db.h"
#include "rocksdb/options.h"
#include "utilities/rlmamlt/workload_config.h"

// 贝叶斯优化内存分配方案
class BayesianMemoryAllocation {
private:
  static constexpr size_t DB_WRITE_BUFFER_SIZE = 128ULL * 1024 * 1024; // 128MB总DB写缓冲区大小
  static constexpr int NUM_COLUMN_FAMILIES = 10;
  static constexpr int MAX_ITERATIONS = 50;
  static constexpr int EXPLORATION_ITERATIONS = 10;
  
  std::vector<rocksdb::ColumnFamilyOptions> cf_options_;
  int num_column_families_;
  
  // 贝叶斯优化相关
  struct Observation {
    std::vector<double> memory_allocation;  // 内存分配比例
    double throughput;                      // 观察到的吞吐量
    double acquisition_value;               // 采集函数值
  };
  
  std::vector<Observation> observations_;
  std::mt19937 rng_;
  
  // 高斯过程回归参数
  double length_scale_ = 1.0;
  double signal_variance_ = 1.0;
  double noise_variance_ = 0.01;
  
public:
  BayesianMemoryAllocation(int num_cfs) : num_column_families_(num_cfs), rng_(std::random_device{}()) {
    std::cout << "贝叶斯优化内存分配方案:" << std::endl;
    std::cout << "  总DB写缓冲区大小: " << (DB_WRITE_BUFFER_SIZE / (1024*1024)) << "MB" << std::endl;
    std::cout << "  LSM树数量: " << num_cfs << std::endl;
    std::cout << "  优化目标: 吞吐量最大化" << std::endl;
    std::cout << "  采集函数: 高斯过程回归" << std::endl;
    std::cout << "  最大迭代次数: " << MAX_ITERATIONS << std::endl;
    
    // 初始化均匀分配
    InitializeUniformAllocation();
  }
  
  // 初始化均匀分配
  void InitializeUniformAllocation() {
    cf_options_.clear();
    // 计算每棵LSM树分配的write buffer size
    size_t write_buffer_size = DB_WRITE_BUFFER_SIZE / num_column_families_;
    
    for (int i = 0; i < num_column_families_; ++i) {
      rocksdb::ColumnFamilyOptions cf_opt;
      
      cf_opt.write_buffer_size = write_buffer_size;
      cf_opt.max_write_buffer_number = 3;
      cf_opt.min_write_buffer_number_to_merge = 1;
      // target_file_size_base 等于 write_buffer_size
      cf_opt.target_file_size_base = write_buffer_size;
      // max_bytes_for_level_base 等于 4 * target_file_size_base
      cf_opt.max_bytes_for_level_base = write_buffer_size * 4;
      cf_opt.level0_file_num_compaction_trigger = 4;
      cf_opt.level0_slowdown_writes_trigger = 20;
      cf_opt.level0_stop_writes_trigger = 36;
      cf_opt.compression = rocksdb::kNoCompression;
      cf_opt.compaction_style = rocksdb::kCompactionStyleLevel;
      
      cf_options_.push_back(cf_opt);
    }
  }
  
  // 高斯过程回归核函数
  double GaussianKernel(const std::vector<double>& x1, const std::vector<double>& x2) {
    double sum = 0.0;
    for (size_t i = 0; i < x1.size(); ++i) {
      double diff = x1[i] - x2[i];
      sum += diff * diff;
    }
    return signal_variance_ * std::exp(-0.5 * sum / (length_scale_ * length_scale_));
  }
  
  // 计算高斯过程回归的均值和方差
  std::pair<double, double> GaussianProcessPrediction(const std::vector<double>& x_new) {
    if (observations_.empty()) {
      return {0.0, signal_variance_};
    }
    
    int n = observations_.size();
    std::vector<std::vector<double>> K(n, std::vector<double>(n));
    std::vector<double> k_star(n);
    
    // 构建协方差矩阵K
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        K[i][j] = GaussianKernel(observations_[i].memory_allocation, 
                                observations_[j].memory_allocation);
        if (i == j) {
          K[i][j] += noise_variance_;
        }
      }
    }
    
    // 计算k_star
    for (int i = 0; i < n; ++i) {
      k_star[i] = GaussianKernel(observations_[i].memory_allocation, x_new);
    }
    
    // 计算均值: μ = k_star^T * K^(-1) * y
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) {
      y[i] = observations_[i].throughput;
    }
    
    // 简化的矩阵求逆（使用Cholesky分解）
    double mean = 0.0;
    double variance = signal_variance_;
    
    if (n == 1) {
      mean = k_star[0] * y[0] / K[0][0];
      variance = signal_variance_ - k_star[0] * k_star[0] / K[0][0];
    } else {
      // 对于多观测点，使用简化计算
      double k_star_sum = 0.0;
      double y_sum = 0.0;
      for (int i = 0; i < n; ++i) {
        k_star_sum += k_star[i];
        y_sum += y[i];
      }
      mean = k_star_sum * y_sum / (n * signal_variance_);
      variance = signal_variance_ - k_star_sum * k_star_sum / (n * signal_variance_);
    }
    
    return {mean, std::max(0.01, variance)};
  }
  
  // 采集函数：期望改进（Expected Improvement）
  double ExpectedImprovement(const std::vector<double>& x) {
    auto [mean, variance] = GaussianProcessPrediction(x);
    
    if (observations_.empty()) {
      return 1.0;  // 探索新区域
    }
    
    double best_throughput = observations_[0].throughput;
    for (const auto& obs : observations_) {
      best_throughput = std::max(best_throughput, obs.throughput);
    }
    
    double improvement = mean - best_throughput;
    double std_dev = std::sqrt(variance);
    
    if (std_dev < 1e-6) {
      return 0.0;
    }
    
    double z = improvement / std_dev;
    double phi = 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));  // 标准正态分布CDF
    double pdf = std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846);  // 标准正态分布PDF
    
    return improvement * phi + std_dev * pdf;
  }
  
  // 生成候选内存分配
  std::vector<double> GenerateCandidateAllocation() {
    std::vector<double> allocation(num_column_families_);
    
    if (observations_.size() < EXPLORATION_ITERATIONS) {
      // 探索阶段：使用Dirichlet分布生成更随机且多样化的分配
      allocation = GenerateDirichletAllocation();
    } else {
      // 利用阶段：基于采集函数优化
      double best_acquisition = -1e9;
      std::vector<double> best_allocation;
      
      // 多次随机采样，选择采集函数值最大的
      for (int trial = 0; trial < 200; ++trial) {  // 增加采样次数
        std::vector<double> candidate = GenerateDirichletAllocation();
        
        double acquisition = ExpectedImprovement(candidate);
        if (acquisition > best_acquisition) {
          best_acquisition = acquisition;
          best_allocation = candidate;
        }
      }
      
      allocation = best_allocation;
    }
    
    return allocation;
  }
  
  // 使用Dirichlet分布生成内存分配（更随机且多样化）
  std::vector<double> GenerateDirichletAllocation() {
    std::vector<double> allocation(num_column_families_);
    double sum = 0.0;
    
    // 使用不同的随机策略
    std::uniform_int_distribution<int> strategy_dist(0, 3);
    int strategy = strategy_dist(rng_);
    
    switch (strategy) {
      case 0: {
        // 策略1：Dirichlet分布（α=1，均匀分布）
        std::gamma_distribution<double> gamma_dist(1.0, 1.0);
        
        for (int i = 0; i < num_column_families_; ++i) {
          allocation[i] = gamma_dist(rng_);
          sum += allocation[i];
        }
        break;
      }
      
      case 1: {
        // 策略2：Dirichlet分布（α=0.5，更集中）
        std::gamma_distribution<double> gamma_dist(0.5, 1.0);
        
        for (int i = 0; i < num_column_families_; ++i) {
          allocation[i] = gamma_dist(rng_);
          sum += allocation[i];
        }
        break;
      }
      
      case 2: {
        // 策略3：对数正态分布（更极端）
        std::lognormal_distribution<double> lognormal_dist(0.0, 1.0);
        
        for (int i = 0; i < num_column_families_; ++i) {
          allocation[i] = lognormal_dist(rng_);
          sum += allocation[i];
        }
        break;
      }
      
      case 3: {
        // 策略4：幂律分布（少数CF占主导）
        std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);
        
        for (int i = 0; i < num_column_families_; ++i) {
          double uniform_val = uniform_dist(rng_);
          allocation[i] = std::pow(uniform_val, 2.0);  // 幂律分布
          sum += allocation[i];
        }
        break;
      }
    }
    
    // 归一化并确保有效性
    if (sum > 1e-10) {  // 避免除以0或非常小的数
      for (int i = 0; i < num_column_families_; ++i) {
        allocation[i] /= sum;
        // 确保每个值至少有一个最小值，避免完全为0
        if (allocation[i] < 1e-6) {
          allocation[i] = 1e-6;
        }
      }
      
      // 重新归一化以确保总和为1
      sum = 0.0;
      for (int i = 0; i < num_column_families_; ++i) {
        sum += allocation[i];
      }
      if (sum > 1e-10) {
        for (int i = 0; i < num_column_families_; ++i) {
          allocation[i] /= sum;
        }
      } else {
        // 如果仍然有问题，使用均匀分配
        double uniform_val = 1.0 / num_column_families_;
        for (int i = 0; i < num_column_families_; ++i) {
          allocation[i] = uniform_val;
        }
      }
    } else {
      // 如果sum为0或太小，使用均匀分配作为后备
      double uniform_val = 1.0 / num_column_families_;
      for (int i = 0; i < num_column_families_; ++i) {
        allocation[i] = uniform_val;
      }
    }
    
    return allocation;
  }
  
  // 更新内存分配
  void UpdateMemoryAllocation(const std::vector<double>& allocation, double throughput) {
    Observation new_obs;
    new_obs.memory_allocation = allocation;
    new_obs.throughput = throughput;
    new_obs.acquisition_value = ExpectedImprovement(allocation);
    
    observations_.push_back(new_obs);
    
    // 更新Column Family选项
    for (int i = 0; i < num_column_families_; ++i) {
      // allocation[i] 是每棵树的write buffer size占比
      // 计算每棵树的write_buffer_size = 占比 × 总DB写缓冲区大小
      size_t new_write_buffer_size = static_cast<size_t>(allocation[i] * DB_WRITE_BUFFER_SIZE);
      
      // 确保在合理范围内
      const size_t MIN_WRITE_BUFFER_SIZE = 64 * 1024;  // 64KB
      const size_t MAX_WRITE_BUFFER_SIZE = DB_WRITE_BUFFER_SIZE;  // 不超过总预算
      
      new_write_buffer_size = std::max(MIN_WRITE_BUFFER_SIZE, new_write_buffer_size);
      new_write_buffer_size = std::min(MAX_WRITE_BUFFER_SIZE, new_write_buffer_size);
      
      cf_options_[i].write_buffer_size = new_write_buffer_size;
      // target_file_size_base 等于 write_buffer_size
      cf_options_[i].target_file_size_base = new_write_buffer_size;
      // max_bytes_for_level_base 等于 4 * target_file_size_base
      cf_options_[i].max_bytes_for_level_base = new_write_buffer_size * 4;
    }
    
    // 调整高斯过程参数
    if (observations_.size() > 5) {
      // 简单的参数调整
      double avg_throughput = 0.0;
      for (const auto& observation : observations_) {
        avg_throughput += observation.throughput;
      }
      avg_throughput /= observations_.size();
      
      signal_variance_ = std::max(0.1, avg_throughput / 1000.0);
      length_scale_ = std::max(0.1, 1.0 - observations_.size() * 0.01);
    }
  }
  
  // 获取当前内存分配（返回每棵树的write buffer size占比）
  std::vector<double> GetCurrentAllocation() const {
    std::vector<double> allocation(num_column_families_);
    for (int i = 0; i < num_column_families_; ++i) {
      // 计算每棵树的write buffer size占比
      allocation[i] = static_cast<double>(cf_options_[i].write_buffer_size) / DB_WRITE_BUFFER_SIZE;
    }
    return allocation;
  }
  
  // 获取Column Family选项
  const rocksdb::ColumnFamilyOptions& GetColumnFamilyOptions(int cf_index) const {
    return cf_options_[cf_index];
  }
  
  // 获取内存分配信息
  std::string GetMemoryAllocationInfo() const {
    std::string info = "贝叶斯优化内存分配方案:\n";
    info += "  总DB写缓冲区大小: " + std::to_string(DB_WRITE_BUFFER_SIZE / (1024*1024)) + "MB\n";
    info += "  LSM树数量: " + std::to_string(num_column_families_) + "\n";
    info += "  优化目标: 吞吐量最大化\n";
    info += "  采集函数: 期望改进(EI)\n";
    info += "  观测次数: " + std::to_string(observations_.size()) + "\n";
    
    if (!observations_.empty()) {
      double best_throughput = observations_[0].throughput;
      for (const auto& obs : observations_) {
        best_throughput = std::max(best_throughput, obs.throughput);
      }
      info += "  最佳吞吐量: " + std::to_string(best_throughput) + " ops/s\n";
    }
    
    return info;
  }
  
  // 获取观测次数
  int GetObservationCount() const {
    return observations_.size();
  }
  
  // 获取优化统计信息
  std::string GetOptimizationStats() const {
    if (observations_.empty()) {
      return "无优化数据";
    }
    
    double best_throughput = observations_[0].throughput;
    double total_throughput = 0.0;
    
    for (const auto& obs : observations_) {
      best_throughput = std::max(best_throughput, obs.throughput);
      total_throughput += obs.throughput;
    }
    
    double avg_throughput = total_throughput / observations_.size();
    
    std::string stats = "优化统计:\n";
    stats += "  观测次数: " + std::to_string(observations_.size()) + "\n";
    stats += "  最佳吞吐量: " + std::to_string(best_throughput) + " ops/s\n";
    stats += "  平均吞吐量: " + std::to_string(avg_throughput) + " ops/s\n";
    stats += "  改进幅度: " + std::to_string((best_throughput - avg_throughput) / avg_throughput * 100) + "%\n";
    
    return stats;
  }
};

// 工作负载生成器（与其他示例保持一致）
class WorkloadGenerator {
private:
  int num_trees_;
  std::vector<std::vector<std::string>> keys_per_cf_;
  std::mt19937 rng_;
  
public:
  WorkloadGenerator(int num_trees) : num_trees_(num_trees), rng_(std::random_device{}()) {
    keys_per_cf_.resize(num_trees);
  }
  
  // 生成自适应CF分布（使用统一配置）
  std::vector<double> GetAdaptiveCFDistribution(int ops_completed, int total_ops,
                                                 const rocksdb::WorkloadConfig& config) {
    double progress = static_cast<double>(ops_completed) / total_ops;
    return config.GetDistribution(progress);
  }
  
  // 执行数据库操作
  rocksdb::Status ExecuteOperation(rocksdb::DB* db, 
                                 const std::vector<rocksdb::ColumnFamilyHandle*>& handles,
                                 const std::vector<double>& cf_distribution,
                                 double update_ratio) {
    // 选择Column Family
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
    
    rocksdb::ColumnFamilyHandle* cf_handle = (cf_idx == 0) ? db->DefaultColumnFamily() : handles[cf_idx - 1];
    
    // 决定操作类型
    bool is_update = (dist(rng_) < update_ratio) && !keys_per_cf_[cf_idx].empty();
    
    std::string key, value;
    if (is_update) {
      // UPDATE操作
      std::uniform_int_distribution<int> key_dist(0, keys_per_cf_[cf_idx].size() - 1);
      key = keys_per_cf_[cf_idx][key_dist(rng_)];
    } else {
      // INSERT操作
      key = "tree_" + std::to_string(cf_idx) + ":key:" + std::to_string(rng_() % 1000000000);
      keys_per_cf_[cf_idx].push_back(key);
    }
    
    // 生成value
    value.resize(100);
    for (int i = 0; i < 100; ++i) {
      value[i] = 'a' + (rng_() % 26);
    }
    
    // 执行写入
    return db->Put(rocksdb::WriteOptions(), cf_handle, key, value);
  }
};

int main(int argc, char* argv[]) {
  // 解析命令行参数
  int total_ops = 1000000;
  int task_size = 50000;
  int num_trees = 10;
  int optimization_interval = 5;  // 每5个任务优化一次
  
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--total_ops" && i + 1 < argc) {
      total_ops = std::stoi(argv[++i]);
    } else if (arg == "--task_size" && i + 1 < argc) {
      task_size = std::stoi(argv[++i]);
    } else if (arg == "--num_trees" && i + 1 < argc) {
      num_trees = std::stoi(argv[++i]);
    } else if (arg == "--opt_interval" && i + 1 < argc) {
      optimization_interval = std::stoi(argv[++i]);
    }
  }
  
  std::cout << "=== 贝叶斯优化内存分配方案测试 ===" << std::endl;
  std::cout << "总操作数: " << total_ops << std::endl;
  std::cout << "任务大小: " << task_size << std::endl;
  std::cout << "LSM树数量: " << num_trees << std::endl;
  std::cout << "优化间隔: " << optimization_interval << " 个任务" << std::endl;
  std::cout << std::endl;
  
  // 创建贝叶斯优化内存分配方案
  BayesianMemoryAllocation memory_allocator(num_trees);
  std::cout << memory_allocator.GetMemoryAllocationInfo() << std::endl;
  
  // 创建数据库
  rocksdb::DB* db;
  rocksdb::Options options;
  options.create_if_missing = true;
  options.create_missing_column_families = true;
  
  // 设置数据库级别选项
  options.max_background_jobs = 4;
  options.max_subcompactions = 2;
  options.use_direct_reads = true;
  options.use_direct_io_for_flush_and_compaction = true;
  //options.max_open_files = 100000;  // 限制最大打开文件数，避免"Too many open files"错误
  
  // 创建Column Family选项
  std::vector<rocksdb::ColumnFamilyDescriptor> cf_descriptors;
  for (int i = 0; i < num_trees; ++i) {
    std::string cf_name = (i == 0) ? rocksdb::kDefaultColumnFamilyName : "tree_" + std::to_string(i);
    cf_descriptors.emplace_back(cf_name, memory_allocator.GetColumnFamilyOptions(i));
  }
  
  // 打开数据库
  std::vector<rocksdb::ColumnFamilyHandle*> handles;
  rocksdb::Status s = rocksdb::DB::Open(options, "/tmp/bayesian_rocksdb", cf_descriptors, &handles, &db);
  
  if (!s.ok()) {
    // 如果数据库打开失败，可能是列族数量不匹配，尝试删除旧数据库并重新创建
    if (s.IsInvalidArgument()) {
      std::cout << "检测到列族数量不匹配，删除旧的数据库目录..." << std::endl;
      rocksdb::DestroyDB("/tmp/bayesian_rocksdb", options);
      
      // 重新创建数据库和所有列族
      s = rocksdb::DB::Open(options, "/tmp/bayesian_rocksdb", &db);
      if (!s.ok()) {
        std::cerr << "无法创建新数据库: " << s.ToString() << std::endl;
        return 1;
      }
      
      // 创建所有列族
      for (int i = 1; i < num_trees; ++i) {
        std::string cf_name = "tree_" + std::to_string(i);
        rocksdb::ColumnFamilyHandle* cf_handle;
        s = db->CreateColumnFamily(memory_allocator.GetColumnFamilyOptions(i), cf_name, &cf_handle);
        if (!s.ok()) {
          std::cerr << "无法创建列族 " << cf_name << ": " << s.ToString() << std::endl;
          delete db;
          return 1;
        }
        delete cf_handle;
      }
      
      // 关闭数据库
      delete db;
      
      // 重新打开数据库，这次包含所有列族
      s = rocksdb::DB::Open(options, "/tmp/bayesian_rocksdb", cf_descriptors, &handles, &db);
    }
    
    if (!s.ok()) {
      std::cerr << "打开数据库失败: " << s.ToString() << std::endl;
      return 1;
    }
  }
  
  std::cout << "数据库打开成功" << std::endl;
  
  // 创建工作负载生成器
  WorkloadGenerator workload_gen(num_trees);
  
  // 定义阶段比例：所有阶段都是50%-50%的insert和update操作
  std::vector<std::pair<double, double>> stage_ratios = {
    {0.5, 0.5},  // 阶段0: 50% insert, 50% update
    {0.5, 0.5},  // 阶段1: 50% insert, 50% update
    {0.5, 0.5},  // 阶段2: 50% insert, 50% update
    {0.5, 0.5},  // 阶段3: 50% insert, 50% update
    {0.5, 0.5},  // 阶段4: 50% insert, 50% update
    {0.5, 0.5},  // 阶段5: 50% insert, 50% update
    {0.5, 0.5},  // 阶段6: 50% insert, 50% update
    {0.5, 0.5},  // 阶段7: 50% insert, 50% update
    {0.5, 0.5},  // 阶段8: 50% insert, 50% update
    {0.5, 0.5}   // 阶段9: 50% insert, 50% update
  };
  
  // 获取工作负载配置
  rocksdb::WorkloadConfig workload_config = 
      rocksdb::WorkloadConfigGenerator::GetConfig(num_trees);
  if (!workload_config.Validate()) {
    std::cerr << "错误: 工作负载配置验证失败!" << std::endl;
    return 1;
  }
  
  std::cout << "工作负载配置: " << num_trees << "棵树, " << workload_config.num_stages << "个阶段" << std::endl;
  
  // 创建性能指标输出文件
  std::string output_dir = "performance_logs";
  // 创建目录（如果不存在）
  #ifdef _WIN32
    _mkdir(output_dir.c_str());
  #else
    mkdir(output_dir.c_str(), 0755);
  #endif
  
  // 生成文件名：方案名_时间戳.txt
  auto now = std::chrono::system_clock::now();
  auto time_t_val = std::chrono::system_clock::to_time_t(now);
  std::stringstream filename_ss;
  filename_ss << output_dir << "/bayesian_" 
              << std::put_time(std::localtime(&time_t_val), "%Y%m%d_%H%M%S") << ".txt";
  std::string metrics_file = filename_ss.str();
  
  std::ofstream metrics_out(metrics_file);
  if (!metrics_out.is_open()) {
    std::cerr << "警告: 无法创建性能指标文件: " << metrics_file << std::endl;
  } else {
    // 写入文件头信息
    metrics_out << "# 性能指标日志文件" << std::endl;
    metrics_out << "# 方案: bayesian" << std::endl;
    metrics_out << "# 树数量: " << num_trees << std::endl;
    metrics_out << "# 总操作数: " << total_ops << std::endl;
    metrics_out << "# 每项任务的操作数: " << task_size << std::endl;
    metrics_out << "# 任务数: " << (total_ops / task_size) << std::endl;
    metrics_out << "# 格式: 任务ID | 吞吐量(ops/s) | 延迟(us) | 测量操作数 | CF分布" << std::endl;
    metrics_out << "# ========================================" << std::endl;
    metrics_out << std::fixed << std::setprecision(2);
  }
  
  // 执行测试
  auto start_time = std::chrono::high_resolution_clock::now();
  int ops_completed = 0;
  int num_tasks = total_ops / task_size;
  
  // 阶段切换检测
  static int last_stage = -1;
  
  // 用于计算平均性能的变量
  int batch_size = 10;  // 每10个任务计算一次平均
  double batch_total_throughput = 0.0;
  double batch_total_latency = 0.0;
  int batch_count = 0;
  
  std::cout << "开始执行测试..." << std::endl;
  std::cout << "性能指标将保存到: " << metrics_file << std::endl;
  
  for (int i = 0; i < num_tasks; ++i) {
    auto task_start_time = std::chrono::high_resolution_clock::now();
    
    // 获取当前阶段
    int current_stage = ops_completed / (total_ops / 10);
    if (current_stage >= 10) current_stage = 9;
    
    // 获取CF分布（使用统一配置）
    std::vector<double> cf_distribution = workload_gen.GetAdaptiveCFDistribution(
        ops_completed, total_ops, workload_config);
    
    // 阶段切换日志输出
    double progress = static_cast<double>(ops_completed) / total_ops;
    int workload_stage = workload_config.GetCurrentStage(progress);
    if (workload_stage != last_stage && workload_stage >= 0 && 
        workload_stage < static_cast<int>(workload_config.stages.size())) {
      std::cout << "=== " << workload_config.stages[workload_stage].description << " ===" << std::endl;
      last_stage = workload_stage;
    }
    
    // 执行任务
    int task_ops = 0;
    double total_latency = 0.0;
    int measured_ops = 0;
    
    for (int j = 0; j < task_size; ++j) {
      // 每10个操作测量一次延迟（提高采样频率以更准确反映延迟信息）
      if (j % 10 == 0) {
        auto op_start = std::chrono::high_resolution_clock::now();
        s = workload_gen.ExecuteOperation(db, handles, cf_distribution, stage_ratios[current_stage].second);
        auto op_end = std::chrono::high_resolution_clock::now();
        
        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(
            op_end - op_start).count();
        total_latency += op_duration;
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
      
      // 打印进度
      if (ops_completed % 100000 == 0) {
        std::cout << "已完成 " << ops_completed << "/" << total_ops << " 操作" << std::endl;
      }
    }
    
    // 计算任务性能指标
    auto task_end_time = std::chrono::high_resolution_clock::now();
    auto task_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        task_end_time - task_start_time).count() / 1000.0;
    double task_throughput = task_ops / task_duration;
    // 计算平均延迟（微秒），保留更高精度
    double task_latency_us = (measured_ops > 0) ? (total_latency / measured_ops) : 0.0;
    double task_latency_ms = task_latency_us / 1000.0;
    
    // 写入性能指标到文件
    if (metrics_out.is_open()) {
      metrics_out << (i + 1) << " | " << task_throughput << " | " << std::fixed << std::setprecision(2) << task_latency_us 
                  << " | " << measured_ops << " | [";
      for (int k = 0; k < num_trees; ++k) {
        metrics_out << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) metrics_out << ", ";
      }
      metrics_out << "]" << std::endl;
      metrics_out.flush();  // 确保立即写入
    }
    
    // 累计用于计算平均性能
    batch_total_throughput += task_throughput;
    batch_total_latency += task_latency_ms;  // 使用毫秒单位进行累计
    batch_count++;
    
    // 贝叶斯优化：定期更新内存分配
    if ((i + 1) % optimization_interval == 0) {
      std::cout << "=== 贝叶斯优化 (任务 " << (i + 1) << ") ===" << std::endl;
      
      // 生成新的候选分配
      std::vector<double> new_allocation = memory_allocator.GenerateCandidateAllocation();
      
      // 更新内存分配
      memory_allocator.UpdateMemoryAllocation(new_allocation, task_throughput);
      
      std::cout << "  当前吞吐量: " << task_throughput << " ops/s" << std::endl;
      std::cout << "  观测次数: " << memory_allocator.GetObservationCount() << std::endl;
      std::cout << "  新内存分配: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << std::fixed << std::setprecision(1) << (new_allocation[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      
      // 计算分配方差，显示随机性
      double mean_allocation = 1.0 / num_trees;
      double variance = 0.0;
      for (int k = 0; k < num_trees; ++k) {
        double diff = new_allocation[k] - mean_allocation;
        variance += diff * diff;
      }
      variance /= num_trees;
      std::cout << "  分配方差: " << std::fixed << std::setprecision(4) << variance << " (越大越随机)" << std::endl;
      
      // 使用 SetOptions 动态更新内存分配，避免重新打开数据库（减少文件句柄累积）
      const size_t DB_WRITE_BUFFER_SIZE = 128ULL * 1024 * 1024; // 128MB总DB写缓冲区大小
      for (int k = 0; k < num_trees; ++k) {
        // 计算每棵树的write_buffer_size = 占比 × 总DB写缓冲区大小
        size_t new_write_buffer_size = static_cast<size_t>(new_allocation[k] * DB_WRITE_BUFFER_SIZE);
        
        // 确保在合理范围内
        const size_t MIN_WRITE_BUFFER_SIZE = 64 * 1024;  // 64KB
        const size_t MAX_WRITE_BUFFER_SIZE = DB_WRITE_BUFFER_SIZE;  // 不超过总预算
        
        new_write_buffer_size = std::max(MIN_WRITE_BUFFER_SIZE, new_write_buffer_size);
        new_write_buffer_size = std::min(MAX_WRITE_BUFFER_SIZE, new_write_buffer_size);
        
        // 使用 SetOptions 动态更新
        std::unordered_map<std::string, std::string> new_options;
        new_options["write_buffer_size"] = std::to_string(new_write_buffer_size);
        new_options["target_file_size_base"] = std::to_string(new_write_buffer_size);
        new_options["max_bytes_for_level_base"] = std::to_string(new_write_buffer_size * 4);
        
        rocksdb::Status opt_status = db->SetOptions(handles[k], new_options);
        if (!opt_status.ok()) {
          std::cerr << "警告: 更新CF " << k << " 的内存分配失败: " << opt_status.ToString() << std::endl;
        }
      }
      
      std::cout << "  内存分配已更新" << std::endl;
    }
    
    // 输出性能指标（每10个任务输出一次）
    if ((i + 1) % 10 == 0) {
      // 计算平均性能
      double avg_throughput = batch_total_throughput / batch_count;
      double avg_latency = batch_total_latency / batch_count;
      
      std::cout << "任务 " << (i + 1) << " 性能指标: 吞吐量=" << task_throughput 
                << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << task_latency_ms 
                << " ms (" << std::setprecision(2) << task_latency_us << " us), 测量操作数=" << measured_ops << std::endl;
      
      // 输出当前CF分布
      std::cout << "  当前CF分布: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << (cf_distribution[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      
      // 输出当前内存分配
      std::vector<double> current_allocation = memory_allocator.GetCurrentAllocation();
      std::cout << "  内存分配: [";
      for (int k = 0; k < num_trees; ++k) {
        std::cout << "CF" << k << ":" << (current_allocation[k] * 100) << "%";
        if (k < num_trees - 1) std::cout << ", ";
      }
      std::cout << "]" << std::endl;
      
      // 输出批次平均性能
      std::cout << "  批次平均性能 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1) 
                << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(4) << avg_latency << " ms" << std::endl;
      
      // 写入批次平均性能到文件
      if (metrics_out.is_open()) {
        metrics_out << "# 批次平均 (任务 " << (i + 1 - batch_count + 1) << "-" << (i + 1) 
                    << "): 平均吞吐量=" << avg_throughput << " ops/s, 平均延迟=" << std::fixed << std::setprecision(2) << (avg_latency * 1000.0) << " us" << std::endl;
        metrics_out.flush();
      }
      
      // 重置批次统计
      batch_total_throughput = 0.0;
      batch_total_latency = 0.0;
      batch_count = 0;
    }
  }
  
  auto end_time = std::chrono::high_resolution_clock::now();
  auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count() / 1000.0;
  
  // 输出最终结果
  std::cout << std::endl;
  std::cout << "=== 测试完成 ===" << std::endl;
  std::cout << "总耗时: " << total_duration << " 秒" << std::endl;
  std::cout << "平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
  std::cout << "内存分配方案: 贝叶斯优化" << std::endl;
  
  // 输出优化统计信息
  std::cout << std::endl;
  std::cout << memory_allocator.GetOptimizationStats() << std::endl;
  
  // 写入最终统计到文件
  if (metrics_out.is_open()) {
    metrics_out << "# ========================================" << std::endl;
    metrics_out << "# 最终统计" << std::endl;
    metrics_out << "# 总耗时: " << total_duration << " 秒" << std::endl;
    metrics_out << "# 平均吞吐量: " << (total_ops / total_duration) << " ops/s" << std::endl;
    metrics_out.close();
    std::cout << "性能指标已保存到: " << metrics_file << std::endl;
  }
  
  // 清理资源
  for (auto* handle : handles) {
    delete handle;
  }
  delete db;
  
  return 0;
}
