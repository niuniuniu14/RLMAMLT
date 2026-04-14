import random
import time
import argparse
import numpy as np
import rocksdb
import logging
import os
from datetime import datetime

class WorkloadGenerator:
    def __init__(self, db_path, num_trees=10, total_ops=20000000, task_size=50000):
        """初始化工作负载生成器
        
        Args:
            db_path: RocksDB数据库路径
            num_trees: LSM树的数量（默认为10）
            total_ops: 总操作数（默认为20000000）
            task_size: 每个任务的操作数（默认为50000）
        """
        self.db_path = db_path
        self.num_trees = num_trees
        self.total_ops = total_ops
        self.task_size = task_size
        self.stage_size = total_ops // 10  # 每个阶段的操作数
        self.current_stage = 0
        self.stage_ops_completed = 0
        
        # 定义10个阶段的insert/update比例
        self.stage_ratios = [
            (0.9, 0.1),  # 阶段1: 90% insert, 10% update
            (0.8, 0.2),  # 阶段2: 80% insert, 20% update
            (0.7, 0.3),  # 阶段3: 70% insert, 30% update
            (0.6, 0.4),  # 阶段4: 60% insert, 40% update
            (0.5, 0.5),  # 阶段5: 50% insert, 50% update
            (0.4, 0.6),  # 阶段6: 40% insert, 60% update
            (0.3, 0.7),  # 阶段7: 30% insert, 70% update
            (0.2, 0.8),  # 阶段8: 20% insert, 80% update
            (0.1, 0.9),  # 阶段9: 10% insert, 90% update
            (0.0, 1.0)   # 阶段10: 0% insert, 100% update
        ]
        
        self.cf_names = self._initialize_cf_names()
        self.db = None
        self.cf_handles = {}
        self.keys_per_cf = {}
        
        # 设置日志
        self._setup_logging()
        
        self.logger.info(f"初始化工作负载生成器: {num_trees}棵树, {total_ops}操作, {task_size}操作/任务")
        
    def _setup_logging(self):
        """设置日志记录"""
        ## 创建logs目录（如果不存在）
        #os.makedirs('logs', exist_ok=True)
        # 创建日志目录
        log_dir = "~/Softwares/Cursor/rocksdb_logs"
        os.makedirs(log_dir, exist_ok=True)
        
        ## 创建日志文件名，包含时间戳
        #timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        #log_filename = f'logs/workload_{self.num_trees}trees_{timestamp}.log'
        # 创建日志文件
        log_file = os.path.join(log_dir, f"workload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

        # 配置日志记录器
        self.logger = logging.getLogger('WorkloadGenerator')
        self.logger.setLevel(logging.INFO)
        
        # 创建文件处理器
        #file_handler = logging.FileHandler(log_filename)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        ## 创建格式化器
        #formatter = logging.Formatter('%(asctime)s - %(message)s')
        # 设置日志格式
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # 添加处理器到日志记录器
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        ## 记录初始配置
        #self.logger.info(f"工作负载生成器初始化: {self.num_trees}棵树, {self.total_ops}操作, 任务大小: {self.task_size}") 
    
    def _initialize_cf_names(self):
        """初始化Column Family名称"""
        return ['default'] + [f'tree_{i}' for i in range(1, self.num_trees)]
    
    def open_db(self):
        """打开RocksDB数据库"""
        ## 创建选项
        # 设置DB选项
        opts = rocksdb.Options()
        opts.create_if_missing = True
        #opts.max_open_files = 300000
        #opts.write_buffer_size = 67108864  # 64MB
        opts.error_if_exists = False
        opts.write_buffer_size = 2 * 1024 * 1024 * 1024  # 2GB总写缓冲区
        opts.max_write_buffer_number = 3
        #opts.target_file_size_base = 67108864  # 64MB
        opts.min_write_buffer_number_to_merge = 1
        
        ## 创建column family选项
        # 设置CF选项
        cf_opts = rocksdb.ColumnFamilyOptions()
        #cf_opts.write_buffer_size = 67108864  # 64MB
        cf_opts.write_buffer_size = 64 * 1024 * 1024  # 64MB每个CF的写缓冲区
        cf_opts.max_write_buffer_number = 3
        #cf_opts.target_file_size_base = 67108864  # 64MB
        cf_opts.min_write_buffer_number_to_merge = 1
        
        ## 创建column family描述符
        #cf_descriptors = []
        #for name in self.cf_names:
        #    cf_descriptors.append(rocksdb.ColumnFamilyDescriptor(name.encode(), cf_opts))
        # 创建列族描述符
        column_families = [rocksdb.ColumnFamilyDescriptor("default", cf_opts)]
        for i in range(1, self.num_trees):
            cf_name = f"tree_{i}"
            column_families.append(rocksdb.ColumnFamilyDescriptor(cf_name, cf_opts))
        
        # 打开数据库
        self.db, self.cf_handles = rocksdb.open_for_read_write(
        #    self.db_path, opts, cf_descriptors
            self.db_path, opts, column_families
        )
        
        # 初始化每个CF的key列表
        for cf_name in self.cf_names:
            self.keys_per_cf[cf_name] = []
            
        self.logger.info(f"数据库已打开: {self.db_path}")
    
    def close_db(self):
        """关闭RocksDB数据库"""
        if self.db:
            for handle in self.cf_handles.values():
                del handle
            del self.db
            self.logger.info("数据库已关闭")
    
    def generate_key(self, cf_name, key_id=None):
        """生成键
        
        Args:
            cf_name: Column Family名称
            key_id: 可选的键ID，如果不指定则随机生成
            
        Returns:
            生成的键
        """
        if key_id is None:
            key_id = random.randint(0, 1000000)
        return f"{cf_name}:key:{key_id:010d}".encode()
    
    def generate_value(self, size=100):
        """生成值
        
        Args:
            size: 值的大小（字节）
            
        Returns:
            生成的值
        """
        return bytes([random.randint(0, 255) for _ in range(size)])
    
    def run_workload(self):
        """运行工作负载"""
        total_start_time = time.time()
        task_start_time = time.time()
        
        ops_completed = 0
        
        while ops_completed < self.total_ops:
            # 获取当前阶段的insert/update比例
            current_stage = ops_completed // self.stage_size
            if current_stage >= len(self.stage_ratios):
                current_stage = len(self.stage_ratios) - 1
            insert_ratio, update_ratio = self.stage_ratios[current_stage]

            # 生成当前任务的操作
            task_ops = min(self.task_size, self.total_ops - ops_completed)
            for _ in range(task_ops):
                # 选择操作类型
                if random.random() < insert_ratio:
                    self._perform_insert()
                else:
                    self._perform_update()
                
                ops_completed += 1
                
                # 记录进度
                if ops_completed % 10000 == 0:
                    self.logger.info(f"已完成 {ops_completed}/{self.total_ops} 操作")
            
            # 计算任务吞吐量
            task_end_time = time.time()
            task_duration = task_end_time - task_start_time
            throughput = task_ops / task_duration if task_duration > 0 else 0
            
            # 记录任务完成信息
            self.logger.info(f"""
任务完成:
- 阶段: {current_stage + 1}/10
- 操作数: {ops_completed}/{self.total_ops}
- Insert比例: {insert_ratio:.2f}
- Update比例: {update_ratio:.2f}
- 吞吐量: {throughput:.2f} ops/s
""")
            
            # 更新任务开始时间
            task_start_time = time.time()
        
        # 计算总吞吐量
        total_duration = time.time() - total_start_time
        total_throughput = self.total_ops / total_duration if total_duration > 0 else 0
        self.logger.info(f"工作负载完成. 总吞吐量: {total_throughput:.2f} ops/s")

    def _perform_insert(self):
        """执行插入操作"""
        ## 实现插入逻辑
        #pass
        if not self.db:
            self.open_db()
            
        # 根据当前阶段选择CF分布
        current_stage = self.stage_ops_completed // self.stage_size
        if current_stage >= len(self.stage_ratios):
            current_stage = len(self.stage_ratios) - 1
            
        # 根据阶段动态调整CF分布权重
        if current_stage < 3:  # 前3个阶段倾向于前几个CF
            weights = [0.4, 0.3, 0.2] + [0.1/(self.num_trees-3)] * (self.num_trees-3)
        elif current_stage < 6:  # 中间3个阶段倾向于中间几个CF
            weights = [0.1/(self.num_trees-3)] * 3 + [0.3, 0.3, 0.2] + [0.1/(self.num_trees-6)] * (self.num_trees-6)
        else:  # 后4个阶段倾向于后几个CF
            weights = [0.1/(self.num_trees-3)] * (self.num_trees-3) + [0.4, 0.3, 0.2]
            
        # 归一化权重
        weights = np.array(weights) / sum(weights)
        
        # 选择CF
        cf_idx = np.random.choice(self.num_trees, p=weights)
        cf_name = self.cf_names[cf_idx]
        cf_handle = self.cf_handles[cf_name.encode()]
        
        # 生成并插入key-value
        key = self.generate_key(cf_name)
        value = self.generate_value()
        self.db.put(rocksdb.WriteOptions(), cf_handle, key, value)
        self.keys_per_cf[cf_name].append(key)
        
        self.stage_ops_completed += 1

    def _perform_update(self):
        """执行更新操作"""
        ## 实现更新逻辑
        #pass
        if not self.db:
            self.open_db()
            
        # 选择有key的CF
        valid_cfs = [cf for cf in self.cf_names if self.keys_per_cf[cf]]
        if not valid_cfs:
            return
            
        # 随机选择一个CF
        cf_name = random.choice(valid_cfs)
        cf_handle = self.cf_handles[cf_name.encode()]
        
        # 从选中的CF中随机选择一个key进行更新
        key = random.choice(self.keys_per_cf[cf_name])
        value = self.generate_value()
        self.db.put(rocksdb.WriteOptions(), cf_handle, key, value)
        
        self.stage_ops_completed += 1

def main():
    parser = argparse.ArgumentParser(description='RocksDB工作负载生成器')
    parser.add_argument('--db_path', type=str, default='/tmp/rocksdb_rlmamlt',
                        help='RocksDB数据库路径')
    parser.add_argument('--num_trees', type=int, default=10,
                        help='LSM树(Column Family)的数量')
    parser.add_argument('--total_ops', type=int, default=20000000,
                        help='总操作数')
    parser.add_argument('--task_size', type=int, default=50000,
                        help='每个任务的操作数')
    
    args = parser.parse_args()
    
    generator = WorkloadGenerator(
        db_path=args.db_path,
        num_trees=args.num_trees,
        total_ops=args.total_ops,
        task_size=args.task_size
    )
    
    try:
        generator.run_workload()
    finally:
        generator.close_db()

if __name__ == "__main__":
    main() 
