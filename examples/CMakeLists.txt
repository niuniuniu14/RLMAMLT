add_executable(simple_example
  simple_example.cc)
target_link_libraries(simple_example
  ${ROCKSDB_LIB})

add_executable(column_families_example
  column_families_example.cc)
target_link_libraries(column_families_example
  ${ROCKSDB_LIB})

add_executable(compact_files_example
  compact_files_example.cc)
target_link_libraries(compact_files_example
  ${ROCKSDB_LIB})

add_executable(c_simple_example
  c_simple_example.c)
target_link_libraries(c_simple_example
  ${ROCKSDB_LIB})

add_executable(optimistic_transaction_example
  optimistic_transaction_example.cc)
target_link_libraries(optimistic_transaction_example
  ${ROCKSDB_LIB})

add_executable(transaction_example
  transaction_example.cc)
target_link_libraries(transaction_example
  ${ROCKSDB_LIB})

add_executable(compaction_filter_example
  compaction_filter_example.cc)
target_link_libraries(compaction_filter_example
  ${ROCKSDB_LIB})

add_executable(options_file_example
  options_file_example.cc)
target_link_libraries(options_file_example
  ${ROCKSDB_LIB})

add_executable(multi_processes_example
  EXCLUDE_FROM_ALL
  multi_processes_example.cc)
target_link_libraries(multi_processes_example
  ${ROCKSDB_LIB})
  
add_executable(rlmamlt_example
  rlmamlt_example.cc
  ../utilities/rlmamlt/rlmamlt_hook.cc
  ../utilities/rlmamlt/rlmamlt_manager.cc
  ../utilities/rlmamlt/rlmamlt_client.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(rlmamlt_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(rocksdb_default_memory_allocation_example
  rocksdb_default_memory_allocation_example.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(rocksdb_default_memory_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(equal_memory_allocation_example
  equal_memory_allocation_example.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(equal_memory_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(bayesian_memory_allocation_example
  bayesian_memory_allocation_example.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(bayesian_memory_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(rule_based_memory_allocation_example
  rule_based_memory_allocation_example.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(rule_based_memory_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(priority_resource_allocation_example
  priority_resource_allocation_example.cc
  ../utilities/rlmamlt/priority_backend.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(priority_resource_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(bayesian_priority_memory_allocation_example
  bayesian_priority_memory_allocation_example.cc
  ../utilities/rlmamlt/priority_backend.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(bayesian_priority_memory_allocation_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(rlmamlt_priority_example
  rlmamlt_priority_example.cc
  ../utilities/rlmamlt/rlmamlt_hook.cc
  ../utilities/rlmamlt/rlmamlt_manager.cc
  ../utilities/rlmamlt/rlmamlt_client.cc
  ../utilities/rlmamlt/priority_backend.cc
  ../utilities/rlmamlt//workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(rlmamlt_priority_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)

add_executable(pr_lsm_p0_example
  pr_lsm_p0_example.cc
  ../utilities/rlmamlt/workload_config.cc
  ../utilities/rlmamlt/preload_workload.cc)
target_link_libraries(pr_lsm_p0_example
  ${ROCKSDB_LIB}
  -L/usr/lib/x86_64-linux-gnu
  -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu
  gflags)
  
  
  
