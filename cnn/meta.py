# 导入json模块，用于处理JSON数据
import json


class Meta(object):
    """
    Meta类：用于管理数据集的元数据
    """
    def __init__(self):
        """
        初始化函数：设置初始元数据值为None
        """
        self.num_train_examples = None  # 训练集样本数量
        self.num_val_examples = None    # 验证集样本数量
        self.num_test_examples = None   # 测试集样本数量

    def save(self, path_to_json_file):
        """
        保存元数据到JSON文件
        
        参数：
        path_to_json_file - JSON文件路径
        """
        with open(path_to_json_file, 'w') as f:  # 打开文件进行写入
            # 构建元数据内容字典
            content = {
                'num_examples': {
                    'train': self.num_train_examples,  # 训练集样本数量
                    'val': self.num_val_examples,      # 验证集样本数量
                    'test': self.num_test_examples     # 测试集样本数量
                }
            }
            json.dump(content, f)  # 将元数据写入JSON文件

    def load(self, path_to_json_file):
        """
        从JSON文件加载元数据
        
        参数：
        path_to_json_file - JSON文件路径
        """
        with open(path_to_json_file, 'r') as f:  # 打开文件进行读取
            content = json.load(f)  # 加载JSON文件内容
            # 解析并设置元数据
            self.num_train_examples = content['num_examples']['train']  # 设置训练集样本数量
            self.num_val_examples = content['num_examples']['val']      # 设置验证集样本数量
            self.num_test_examples = content['num_examples']['test']     # 设置测试集样本数量
