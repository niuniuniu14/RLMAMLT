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
            num_trees: LSM树(Column Family)的数量
            total_ops: 总操作数
            task_size: 每个任务包含的操作数
        """
        self.db_path = db_path
        self.num_trees = num_trees
        self.total_ops = total_ops
        self.task_size = task_size
        self.cf_names = self._initialize_cf_names()
        self.db = None
        self.cf_handles = {}
        self.keys_per_cf = {}
        
        # 设置日志
        self._setup_logging()
        
    def _setup_logging(self):
        """设置日志记录"""
        ## 创建logs目录（如果不存在）
        #os.makedirs('logs', exist_ok=True)
        # 创建日志目录
        log_dir = "home/niusongdeng/Softwares/Cursor/rocksdb_logs"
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
        
        # 记录初始配置
        self.logger.info(f"工作负载生成器初始化: {self.num_trees}棵树, {self.total_ops}操作, 任务大小: {self.task_size}")
    
    def _initialize_cf_names(self):
        """初始化Column Family名称"""
        return ['default'] + [f'tree_{i}' for i in range(1, self.num_trees)]
    
    def open_db(self):
        """打开RocksDB数据库"""
        # 创建选项
        opts = rocksdb.Options()
        opts.create_if_missing = True
        opts.max_open_files = 300000
        opts.write_buffer_size = 67108864  # 64MB
        opts.max_write_buffer_number = 3
        opts.target_file_size_base = 67108864  # 64MB
        
        # 创建column family选项
        cf_opts = rocksdb.ColumnFamilyOptions()
        cf_opts.write_buffer_size = 67108864  # 64MB
        cf_opts.max_write_buffer_number = 3
        cf_opts.target_file_size_base = 67108864  # 64MB
        
        # 创建column family描述符
        cf_descriptors = []
        for name in self.cf_names:
            cf_descriptors.append(rocksdb.ColumnFamilyDescriptor(name.encode(), cf_opts))
        
        # 打开数据库
        self.db, self.cf_handles = rocksdb.open_for_read_write(
            self.db_path, opts, cf_descriptors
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
    
    def run_workload(self, update_ratio=0.5):
        """运行工作负载
        
        Args:
            update_ratio: update操作的比例，剩余为insert操作
        """
        if not self.db:
            self.open_db()
        
        ops_completed = 0
        write_opts = rocksdb.WriteOptions()
        
        # 记录开始时间
        start_time = time.time()
        task_start_time = start_time
        
        # 动态分布函数，决定操作分配到哪个CF
        def get_cf_distribution():
            # 前20%任务倾向于前3个CF
            if ops_completed < self.total_ops * 0.2:
                weights = np.array([0.4, 0.3, 0.2] + [0.1 / (self.num_trees - 3)] * (self.num_trees - 3))
            # 接下来30%任务倾向于后两个CF
            elif ops_completed < self.total_ops * 0.5:
                weights = np.array([0.1 / (self.num_trees - 2)] * (self.num_trees - 2) + [0.5, 0.4])
            # 剩余任务均匀分布
            else:
                weights = np.array([1.0 / self.num_trees] * self.num_trees)
            
            # 归一化权重
            return weights / weights.sum()
        
        # 开始执行操作
        while ops_completed < self.total_ops:
            # 更新分布
            cf_distribution = get_cf_distribution()
            
            # 选择Column Family
            cf_idx = np.random.choice(self.num_trees, p=cf_distribution)
            cf_name = self.cf_names[cf_idx]
            cf_handle = self.cf_handles[cf_name.encode()]
            
            # 决定操作类型
            if random.random() < update_ratio and self.keys_per_cf[cf_name]:
                # 执行UPDATE操作
                key = random.choice(self.keys_per_cf[cf_name])
                value = self.generate_value()
                self.db.put(write_opts, cf_handle, key, value)
                op_type = 'update'
            else:
                # 执行INSERT操作
                key = self.generate_key(cf_name)
                value = self.generate_value()
                self.db.put(write_opts, cf_handle, key, value)
                self.keys_per_cf[cf_name].append(key)
                op_type = 'insert'
            
            ops_completed += 1
            
            # 打印进度
            if ops_completed % 10000 == 0:
                self.logger.info(f"已完成 {ops_completed}/{self.total_ops} 操作")
            
            # 检查任务是否完成
            if ops_completed % self.task_size == 0:
                task_end_time = time.time()
                task_duration = task_end_time - task_start_time
                
                if task_duration > 0:
                    ops_per_second = self.task_size / task_duration
                    self.logger.info(f"任务完成: {ops_completed} 操作, 吞吐量: {ops_per_second:.2f} ops/s")
                
                # 更新任务开始时间
                task_start_time = time.time()
                
                # 随机变化update_ratio，模拟不同任务的不同负载特征
                update_ratio = random.uniform(0.3, 0.9)
                self.logger.info(f"调整update_ratio为: {update_ratio:.2f}")
        
        # 计算总吞吐量
        total_duration = time.time() - start_time
        if total_duration > 0:
            total_throughput = self.total_ops / total_duration
            self.logger.info(f"工作负载完成. 总吞吐量: {total_throughput:.2f} ops/s")

def main():
    parser = argparse.ArgumentParser(description='RocksDB工作负载生成器')
    parser.add_argument('--db_path', type=str, default='/tmp/rocksdb_rlmamlt',
                        help='RocksDB数据库路径')
    parser.add_argument('--num_trees', type=int, default=5,
                        help='LSM树(Column Family)的数量')
    parser.add_argument('--total_ops', type=int, default=10000000,
                        help='总操作数')
    parser.add_argument('--task_size', type=int, default=50000,
                        help='每个任务包含的操作数')
    parser.add_argument('--update_ratio', type=float, default=0.5,
                        help='初始update操作的比例')
    
    args = parser.parse_args()
    
    generator = WorkloadGenerator(
        db_path=args.db_path,
        num_trees=args.num_trees,
        total_ops=args.total_ops,
        task_size=args.task_size
    )
    
    try:
        generator.run_workload(update_ratio=args.update_ratio)
    finally:
        generator.close_db()

if __name__ == "__main__":
    main() 
