#include "rocksdb/rlmamlt.h"
#include "db/db_impl/db_impl.h"
#include "db/write_batch_internal.h"

namespace ROCKSDB_NAMESPACE {

// 这个文件实现了将RLMAMLT系统集成到RocksDB的钩子函数

// 当写入操作发生时，报告给RLMAMLT管理器
void ReportWriteOperation(
    const WriteBatch* batch, uint32_t cf_id, const std::string& operation_type) {
  auto* manager = RLMAMLTManager::GetInstance();
  if (manager) {
    manager->ReportOperation(operation_type, cf_id);
  }
}

// 从WriteBatch中提取操作类型并报告
Status ProcessWriteBatchWithRLMAMLT(
    const WriteBatch* batch,
    const WriteOptions& write_options) {
  if (batch == nullptr) {
    return Status::InvalidArgument("WriteBatch is nullptr");
  }
  
  class Handler : public WriteBatch::Handler {
   public:
    Status PutCF(uint32_t column_family_id, const Slice& key,
                 const Slice& value) override {
      ReportWriteOperation(nullptr, column_family_id, "insert");
      return Status::OK();
    }
    
    Status DeleteCF(uint32_t column_family_id, const Slice& key) override {
      // 可以考虑将删除也计入操作统计
      return Status::OK();
    }
    
    Status DeleteRangeCF(uint32_t column_family_id, const Slice& begin_key,
                         const Slice& end_key) override {
      // 可以考虑将范围删除也计入操作统计
      return Status::OK();
    }
    
    Status MergeCF(uint32_t column_family_id, const Slice& key,
                   const Slice& value) override {
      ReportWriteOperation(nullptr, column_family_id, "update");
      return Status::OK();
    }
    
    Status SingleDeleteCF(uint32_t column_family_id, const Slice& key) override {
      // 可以考虑将单点删除也计入操作统计
      return Status::OK();
    }
  };
  
  Handler handler;
  return batch->Iterate(&handler);
}

// 初始化RLMAMLT管理器并注册所有Column Family
Status InitializeRLMAMLT(
    DB* db, const std::string& server_ip, int server_port) {
  if (db == nullptr) {
    return Status::InvalidArgument("DB is nullptr");
  }
  
  auto* manager = RLMAMLTManager::GetInstance();
  Status s = manager->Initialize(server_ip, server_port);
  if (!s.ok()) {
    return s;
  }
  
  // 获取所有Column Family
//  std::vector<ColumnFamilyHandle*> handles;
//  s = db->ListColumnFamilies(db->GetOptions(), &handles);
  std::vector<std::string> column_family_names;
  s = DB::ListColumnFamilies(db->GetDBOptions(), db->GetName(), &column_family_names);
  if (!s.ok()) {
    return s;
  }
  
  // 注册所有Column Family
//  for (auto* handle : handles) {
//    manager->RegisterColumnFamily(handle->GetID(), handle);

  for (const auto& name : column_family_names) {
    ColumnFamilyHandle* handle;
    s = db->CreateColumnFamily(ColumnFamilyOptions(), name, &handle);
    if (s.ok()) {
      manager->RegisterColumnFamily(handle->GetID(), handle);
    }
  }
  
  // 启动性能监控
  manager->StartPerformanceMonitoring(db);
  
  return Status::OK();
}

// 停止RLMAMLT系统
Status ShutdownRLMAMLT() {
  auto* manager = RLMAMLTManager::GetInstance();
  if (manager) {
    manager->StopPerformanceMonitoring();
    // manager实例是单例，会在程序结束时自动清理
    return Status::OK();
  }
  
  return Status::InvalidArgument("RLMAMLT manager not initialized");
}

}  // namespace ROCKSDB_NAMESPACE 
