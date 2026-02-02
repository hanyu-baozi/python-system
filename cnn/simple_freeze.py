# 导入必要的库
import tensorflow.compat.v1 as tf
import os
import numpy as np
from model import Model  # 导入模型定义

# 禁用TensorFlow 2.x行为，确保使用1.x API
tf.disable_v2_behavior()


def simple_freeze():
    """
    简单的模型冻结函数：将训练好的TensorFlow模型转换为冻结图(.pb文件)
    冻结图包含了模型的结构和权重，可用于部署和推理
    """
    # 重置默认图
    tf.reset_default_graph()
    
    # 创建占位符作为模型输入，形状为[batch_size, height, width, channels]
    input_placeholder = tf.placeholder(tf.float32, shape=(None, 54, 54, 3), name='input_image')
    # 固定dropout_rate为0.0用于推理（推理时不使用dropout）
    drop_rate = 0.0
    
    # 构建模型，获取长度和数字的logits
    length_logits, digits_logits = Model.inference(input_placeholder, drop_rate)
    
    # 重命名输出节点，方便后续转换和使用
    length_output = tf.identity(length_logits, name='length_output')  # 数字长度输出
    digits_output = tf.identity(digits_logits, name='digits_output')  # 每个位置数字输出
    
    # 打印输入输出节点名称，方便后续使用
    print(f"输入节点: {input_placeholder.name}")
    print(f"输出节点: {length_output.name}, {digits_output.name}")
    
    # 创建TensorFlow会话
    with tf.Session() as sess:
        # 初始化所有变量
        sess.run(tf.global_variables_initializer())
        
        # 加载预训练权重
        saver = tf.train.Saver()
        saver.restore(sess, './logs/train/model.ckpt-15000')  # 从检查点加载权重
        print("权重加载成功")
        
        # 定义输出节点名称列表
        output_node_names = [
            'length_output',
            'digits_output'
        ]
        
        # 冻结图：将变量转换为常量，移除不必要的节点
        frozen_graph_def = tf.graph_util.convert_variables_to_constants(
            sess,  # 当前会话
            sess.graph_def,  # 图定义
            output_node_names  # 输出节点名称列表
        )
        
        # 保存冻结图到文件
        frozen_graph_path = './frozen_model_simple.pb'
        with open(frozen_graph_path, 'wb') as f:
            f.write(frozen_graph_def.SerializeToString())
        print(f"冻结图保存成功: {frozen_graph_path}")
        
        # 验证冻结图
        print("\n验证冻结图...")
        # 检查是否包含dropout节点
        for node in frozen_graph_def.node:
            if 'dropout' in node.name.lower():
                print(f"发现dropout节点: {node.name}")
        
        # 打印冻结图节点总数
        print("\n冻结图节点总数: {}".format(len(frozen_graph_def.node)))


if __name__ == "__main__":
    # 执行模型冻结
    simple_freeze()