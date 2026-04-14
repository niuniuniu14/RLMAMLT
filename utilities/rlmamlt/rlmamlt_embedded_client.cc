#include "rocksdb/rlmamlt.h"

#include <Python.h>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>
#include <iostream>
#include <fstream>

#include "rocksdb/status.h"

namespace ROCKSDB_NAMESPACE {

// 嵌入Python的RLMAMLT客户端
// 直接在C++进程中运行Python代码，消除网络通信开销
class RLMAMLTEmbeddedClient {
public:
  RLMAMLTEmbeddedClient(int state_dim = 10, int action_dim = 10) 
      : state_dim_(state_dim), 
        action_dim_(action_dim),
        python_initialized_(false),
        controller_initialized_(false) {
    
    // 延迟初始化Python，在第一次使用时初始化
  }
  
  ~RLMAMLTEmbeddedClient() {
    CleanupPython();
  }
  
  // 初始化Python解释器
  Status InitializePython() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (python_initialized_) {
      return Status::OK();
    }
    
    if (Py_IsInitialized()) {
      python_initialized_ = true;
      return Status::OK();
    }
    
    // 初始化Python解释器
    Py_Initialize();
    if (!Py_IsInitialized()) {
      return Status::InvalidArgument("无法初始化Python解释器");
    }
    
    // 添加当前目录到Python路径
    PyObject* sys_path = PySys_GetObject("path");
    PyObject* path = PyUnicode_DecodeFSDefault(".");
    PyList_Append(sys_path, path);
    Py_DECREF(path);
    
    // 添加python目录到路径
    std::string python_dir = "./python";
    PyObject* python_dir_obj = PyUnicode_DecodeFSDefault(python_dir.c_str());
    PyList_Append(sys_path, python_dir_obj);
    Py_DECREF(python_dir_obj);
    
    python_initialized_ = true;
    return Status::OK();
  }
  
  // 初始化Python控制器
  Status InitializeController() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (controller_initialized_) {
      return Status::OK();
    }
    
    Status s = InitializePython();
    if (!s.ok()) {
      return s;
    }
    
    // 导入rocksdb_adapter模块
    PyObject* adapter_module = PyImport_ImportModule("rocksdb_adapter");
    if (!adapter_module) {
      PyErr_Print();
      return Status::InvalidArgument("无法导入rocksdb_adapter模块");
    }
    
    // 获取SimpleRLMAMLTController类
    PyObject* controller_class = PyObject_GetAttrString(adapter_module, "SimpleRLMAMLTController");
    Py_DECREF(adapter_module);
    
    if (!controller_class) {
      PyErr_Print();
      return Status::InvalidArgument("无法获取SimpleRLMAMLTController类");
    }
    
    // 创建控制器实例
    PyObject* args = PyTuple_New(2);
    PyObject* state_dim = PyLong_FromLong(state_dim_);
    PyObject* action_dim = PyLong_FromLong(action_dim_);
    PyTuple_SetItem(args, 0, state_dim);
    PyTuple_SetItem(args, 1, action_dim);
    
    controller_obj_ = PyObject_CallObject(controller_class, args);
    Py_DECREF(controller_class);
    Py_DECREF(args);
    
    if (!controller_obj_) {
      PyErr_Print();
      return Status::InvalidArgument("无法创建SimpleRLMAMLTController实例");
    }
    
    controller_initialized_ = true;
    return Status::OK();
  }
  
  // 报告操作类型
  Status ReportOperation(const std::string& operation_type, uint32_t cf_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!controller_initialized_) {
      Status s = InitializeController();
      if (!s.ok()) {
        return s;
      }
    }
    
    // 调用update_cf_operations方法
    PyObject* method = PyObject_GetAttrString(controller_obj_, "update_cf_operations");
    if (!method) {
      PyErr_Print();
      return Status::InvalidArgument("无法获取update_cf_operations方法");
    }
    
    PyObject* args = PyTuple_New(2);
    PyObject* op_type = PyUnicode_FromString(operation_type.c_str());
    PyObject* cf_id_obj = PyLong_FromLong(cf_id);
    PyTuple_SetItem(args, 0, cf_id_obj);
    PyTuple_SetItem(args, 1, op_type);
    
    PyObject* result = PyObject_CallObject(method, args);
    Py_DECREF(method);
    Py_DECREF(args);
    
    if (!result) {
      PyErr_Print();
      return Status::InvalidArgument("调用update_cf_operations失败");
    }
    
    Py_DECREF(result);
    return Status::OK();
  }
  
  // 报告性能指标
  Status ReportPerformanceMetrics(double throughput, double latency) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!controller_initialized_) {
      Status s = InitializeController();
      if (!s.ok()) {
        return s;
      }
    }
    
    // 调用update_metrics方法
    PyObject* method = PyObject_GetAttrString(controller_obj_, "update_metrics");
    if (!method) {
      PyErr_Print();
      return Status::InvalidArgument("无法获取update_metrics方法");
    }
    
    PyObject* args = PyTuple_New(2);
    PyObject* throughput_obj = PyFloat_FromDouble(throughput);
    PyObject* latency_obj = PyFloat_FromDouble(latency);
    PyTuple_SetItem(args, 0, throughput_obj);
    PyTuple_SetItem(args, 1, latency_obj);
    
    PyObject* result = PyObject_CallObject(method, args);
    Py_DECREF(method);
    Py_DECREF(args);
    
    if (!result) {
      PyErr_Print();
      return Status::InvalidArgument("调用update_metrics失败");
    }
    
    // 解析返回的分配结果
    if (PyDict_Check(result)) {
      // 结果已经存储在controller中，可以在GetMemoryAllocation中获取
      Py_DECREF(result);
      return Status::OK();
    }
    
    Py_DECREF(result);
    return Status::OK();
  }
  
  // 更新任务ID
  Status UpdateTaskId(uint32_t task_id) {
    // 嵌入式版本不需要单独的任务ID更新
    // 任务ID可以通过其他方式传递
    return Status::OK();
  }
  
  // 获取内存分配策略
  Status GetMemoryAllocation(
      const std::vector<uint32_t>& cf_ids,
      std::unordered_map<uint32_t, double>* allocations) {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (!controller_initialized_) {
      Status s = InitializeController();
      if (!s.ok()) {
        return s;
      }
    }
    
    // 先获取当前性能指标（从外部传入，这里使用默认值触发分配）
    // 实际上分配已经在ReportPerformanceMetrics中计算
    // 我们需要直接从controller获取最后一次的分配结果
    
    // 方法1：调用get_cf_load_info然后基于负载计算分配
    // 方法2：直接调用update_metrics获取分配结果
    
    // 使用简单方法：调用update_metrics获取分配
    PyObject* method = PyObject_GetAttrString(controller_obj_, "update_metrics");
    if (!method) {
      PyErr_Print();
      return Status::InvalidArgument("无法获取update_metrics方法");
    }
    
    // 获取最后的性能指标（需要外部传入，这里使用默认值）
    // 为了获取分配，我们使用一个小的性能更新
    PyObject* args = PyTuple_New(2);
    PyObject* throughput_obj = PyFloat_FromDouble(last_throughput_);
    PyObject* latency_obj = PyFloat_FromDouble(last_latency_);
    PyTuple_SetItem(args, 0, throughput_obj);
    PyTuple_SetItem(args, 1, latency_obj);
    
    PyObject* result = PyObject_CallObject(method, args);
    Py_DECREF(method);
    Py_DECREF(args);
    
    if (!result) {
      PyErr_Print();
      return Status::InvalidArgument("调用update_metrics失败");
    }
    
    // 解析分配结果
    if (PyDict_Check(result)) {
      PyObject* key, *value;
      Py_ssize_t pos = 0;
      
      while (PyDict_Next(result, &pos, &key, &value)) {
        // 获取CF ID
        const char* key_str = PyUnicode_AsUTF8(key);
        if (!key_str) continue;
        
        uint32_t cf_id = std::stoul(key_str);
        
        // 获取分配比例
        double ratio = PyFloat_AsDouble(value);
        if (PyErr_Occurred()) {
          PyErr_Clear();
          continue;
        }
        
        (*allocations)[cf_id] = ratio;
      }
      
      Py_DECREF(result);
      return Status::OK();
    }
    
    Py_DECREF(result);
    
    // 如果没有返回分配，使用均匀分配作为回退
    double ratio = 1.0 / cf_ids.size();
    for (uint32_t cf_id : cf_ids) {
      (*allocations)[cf_id] = ratio;
    }
    
    return Status::OK();
  }
  
  // 设置最后的性能指标（用于获取分配时使用）
  void SetLastMetrics(double throughput, double latency) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_throughput_ = throughput;
    last_latency_ = latency;
  }
  
  bool IsInitialized() const {
    return controller_initialized_;
  }
  
private:
  void CleanupPython() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (controller_obj_) {
      Py_DECREF(controller_obj_);
      controller_obj_ = nullptr;
    }
    
    if (python_initialized_ && Py_IsInitialized()) {
      Py_FinalizeEx();
      python_initialized_ = false;
    }
    
    controller_initialized_ = false;
  }
  
  int state_dim_;
  int action_dim_;
  bool python_initialized_;
  bool controller_initialized_;
  PyObject* controller_obj_ = nullptr;
  mutable std::mutex mutex_;
  double last_throughput_ = 0.0;
  double last_latency_ = 0.0;
};

// 全局嵌入式客户端实例
static std::unique_ptr<RLMAMLTEmbeddedClient> g_embedded_client = nullptr;
static std::mutex g_embedded_client_mutex;

}  // namespace ROCKSDB_NAMESPACE


