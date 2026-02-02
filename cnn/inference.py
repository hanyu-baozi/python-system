# 导入必要的库
import tensorflow as tf
import numpy as np
from PIL import Image
import os


class SVHNInference:
    """
    SVHNInference类：用于加载训练好的模型并进行图像数字序列识别
    """
    def __init__(self, checkpoint_path):
        """
        初始化函数
        
        参数：
        checkpoint_path - 模型检查点文件路径
        """
        self.checkpoint_path = checkpoint_path  # 模型检查点路径
        self.graph = tf.compat.v1.Graph()  # 创建新的计算图
        self.sess = None  # TensorFlow会话
        self.image_input = None  # 图像输入占位符
        self.length_logits = None  # 数字长度的logits
        self.digits_logits = None  # 每个位置数字的logits
        self._load_model()  # 加载模型
    
    def _load_model(self):
        """
        从检查点加载训练好的模型
        """
        with self.graph.as_default():
            # 创建输入图像的占位符
            self.image_input = tf.compat.v1.placeholder(tf.float32, shape=[None, 54, 54, 3], name='input_image')
            
            # 导入模型架构
            from model import Model
            self.length_logits, self.digits_logits = Model.inference(self.image_input, drop_rate=0.0)  # 推理时不使用dropout
            
            # 创建softmax预测
            self.length_pred = tf.compat.v1.argmax(self.length_logits, axis=1)  # 数字长度预测
            self.digits_pred = tf.compat.v1.argmax(self.digits_logits, axis=2)  # 每个位置数字预测
            
            # 初始化会话并恢复权重
            self.sess = tf.compat.v1.Session(graph=self.graph)
            saver = tf.compat.v1.train.Saver()
            saver.restore(self.sess, self.checkpoint_path)
            print(f"Model loaded from {self.checkpoint_path}")
    
    def preprocess_image(self, image_path):
        """
        对图像进行预处理，使其适合模型输入
        
        参数：
        image_path - 图像文件路径
        
        返回：
        预处理后的图像，形状为[1, 54, 54, 3]
        """
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 调整图像大小为64x64（与训练时一致）
        image = image.resize((64, 64))
        
        # 转换为numpy数组并归一化到[-1, 1]范围
        image_array = np.array(image, dtype=np.float32) / 255.0
        image_array = (image_array - 0.5) * 2.0
        
        # 中心裁剪为54x54（与训练时的随机裁剪不同）
        h, w = image_array.shape[:2]
        crop_h = (h - 54) // 2
        crop_w = (w - 54) // 2
        image_array = image_array[crop_h:crop_h+54, crop_w:crop_w+54, :]
        
        # 添加批次维度
        return np.expand_dims(image_array, axis=0)
    
    def predict(self, image_path):
        """
        从图像中预测数字
        
        参数：
        image_path - 图像文件路径
        
        返回：
        包含预测结果的字典，包括长度、数字列表和完整数字字符串
        """
        # 预处理图像
        preprocessed_image = self.preprocess_image(image_path)
        
        # 运行推理
        length, digits = self.sess.run([self.length_pred, self.digits_pred], 
                                      feed_dict={self.image_input: preprocessed_image})
        
        # 后处理结果
        length = int(length[0])  # 转换为整数
        digits = digits[0].tolist()[:length]  # 只保留预测长度的数字
        
        # 将数字从0-10转换为0-9（10表示空白）
        digits = [d if d < 10 else '' for d in digits]
        digits = [str(d) if d != '' else '' for d in digits]
        
        return {
            'length': length,  # 预测的数字长度
            'digits': digits,  # 数字列表
            'full_digits': ''.join(digits)  # 完整数字字符串
        }
    
    def close(self):
        """
        关闭TensorFlow会话
        """
        if self.sess:
            self.sess.close()


# 示例用法
if __name__ == "__main__":
    # 创建SVHNInference实例，加载模型
    model = SVHNInference('./logs/train/model.ckpt-9000')
    # 预测测试图像
    result = model.predict('./test_image.jpg')
    # 打印预测结果
    print(f"Prediction: {result['full_digits']}")  # 完整数字字符串
    print(f"Length: {result['length']}")  # 数字长度
    print(f"Digits: {result['digits']}")  # 数字列表
    # 关闭会话
    model.close()