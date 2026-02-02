# 导入必要的库
import os
import sys
# 添加父目录到Python路径，以便导入model模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tensorflow.compat.v1 as tf
from PIL import Image
from flask import Flask, request, jsonify, render_template

# 创建Flask应用实例
app = Flask(__name__)

# 模型路径：指向训练好的模型检查点
checkpoint_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs', 'train', 'model.ckpt-15000')


# 定义SVHN模型类，用于加载模型和进行预测
class SVHNModel:
    def __init__(self, checkpoint_path):
        """
        初始化SVHN模型
        
        参数：
        checkpoint_path - 模型检查点文件路径
        """
        # 初始化TensorFlow 1.x会话和图
        self.graph = tf.Graph()
        with self.graph.as_default():
            # 创建输入占位符
            self.input_image = tf.placeholder(tf.float32, [None, 54, 54, 3], name='input_image')  # 输入图像
            self.drop_rate = tf.placeholder(tf.float32, name='drop_rate')  # Dropout率
            
            # 导入模型架构
            from model import Model
            self.length_logits, self.digits_logits = Model.inference(self.input_image, self.drop_rate)
            
            # 计算预测结果
            self.length_pred = tf.argmax(self.length_logits, axis=1)  # 数字长度预测
            self.digits_pred = tf.argmax(self.digits_logits, axis=2)  # 每个位置数字预测
            
            # 计算概率（使用softmax函数）
            self.length_probs = tf.nn.softmax(self.length_logits)  # 长度预测概率
            self.digits_probs = tf.nn.softmax(self.digits_logits)  # 数字预测概率
            
            # 初始化TensorFlow会话
            self.sess = tf.Session()
            
            # 创建saver并恢复模型权重
            saver = tf.train.Saver()
            saver.restore(self.sess, checkpoint_path)
            print(f"Model restored from {checkpoint_path}")
    
    def preprocess_image(self, image):
        """
        预处理图片：调整大小、归一化
        
        参数：
        image - PIL图像对象
        
        返回：
        预处理后的图像数组，形状为[1, 54, 54, 3]
        """
        # 调整图像大小为54x54
        image = image.resize((54, 54))
        # 转换为numpy数组
        image = np.array(image, dtype=np.float32)
        # 归一化到[0, 1]范围
        image = image / 255.0
        # 增加batch维度
        image = np.expand_dims(image, axis=0)
        return image
    
    def predict(self, image):
        """
        预测图片中的数字
        
        参数：
        image - PIL图像对象
        
        返回：
        包含预测结果的字典，包括长度、概率、数字列表和每个数字的概率
        """
        # 预处理图像
        processed_image = self.preprocess_image(image)
        
        # 运行模型进行预测
        feed_dict = {
            self.input_image: processed_image,
            self.drop_rate: 0.0  # 预测时不使用dropout
        }
        
        # 获取预测结果和概率
        length_pred, digits_pred, length_probs, digits_probs = self.sess.run(
            [self.length_pred, self.digits_pred, self.length_probs, self.digits_probs],
            feed_dict=feed_dict
        )
        
        # 处理预测结果
        result = {
            'length': int(length_pred[0]),  # 预测的数字长度
            'length_prob': float(np.max(length_probs[0])),  # 长度预测的最大概率
            'digits': [],  # 数字列表
            'digits_probs': []  # 每个数字的概率
        }
        
        # 处理每个位置的数字预测结果
        for i in range(5):
            digit = int(digits_pred[0][i])
            # 将10转换为空白（模型设计中的空白类）
            result_digit = digit if digit < 10 else ''
            # 获取当前位置数字预测的最大概率
            result_prob = float(np.max(digits_probs[0][i]))
            
            result['digits'].append(result_digit)
            result['digits_probs'].append(result_prob)
        
        return result
    
    def close(self):
        """
        关闭TensorFlow会话
        """
        self.sess.close()


# 初始化模型
tf_model = SVHNModel(checkpoint_path)


# Flask路由：首页
@app.route('/')
def index():
    """返回首页HTML模板"""
    return render_template('index_tf.html')


# Flask路由：预测API
@app.route('/predict', methods=['POST'])
def predict_api():
    """
    处理图片上传并返回预测结果
    
    请求：POST /predict，表单包含名为'file'的图片文件
    响应：JSON格式的预测结果
    """
    # 检查请求中是否包含文件
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    # 检查文件名是否为空
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # 读取图片文件
        image = Image.open(file.stream)
        # 确保图片为RGB格式
        if image.mode != 'RGB':
            image = image.convert('RGB')
        # 调用模型进行预测
        result = tf_model.predict(image)
        # 返回JSON格式的预测结果
        return jsonify(result)
    except Exception as e:
        # 处理异常，返回错误信息
        return jsonify({'error': str(e)}), 500


# 主函数
if __name__ == '__main__':
    # 确保templates目录存在
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
    # 启动Flask应用
    app.run(debug=True, host='0.0.0.0', port=5000)  # 启用调试模式，监听所有网络接口，端口5000
