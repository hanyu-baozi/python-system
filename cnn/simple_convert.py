# 导入必要的库
import tensorflow.compat.v1 as tf
import tf2onnx  # 用于将TensorFlow模型转换为ONNX格式
import os
import numpy as np

# 禁用TensorFlow 2.x行为，确保使用1.x API
tf.disable_v2_behavior()


def convert_tf_to_onnx_simple():
    """
    将TensorFlow模型转换为ONNX格式的简单实现
    """
    # 设置模型路径
    checkpoint_path = './logs/train/model.ckpt-15000'  # 模型检查点路径
    meta_path = checkpoint_path + '.meta'  # 模型meta文件路径
    
    # 检查meta文件是否存在
    if not os.path.exists(meta_path):
        print(f"Meta file not found: {meta_path}")
        return
    
    # 重置默认图
    tf.reset_default_graph()
    
    # 手动创建输入张量，替代原始模型中的IteratorGetNext
    input_tensor = tf.placeholder(tf.float32, shape=(None, 54, 54, 3), name='input_image')
    
    # 导入meta图，但不导入数据迭代器部分
    with tf.Session() as sess:
        # 导入meta图，使用input_map替换原始输入节点
        saver = tf.train.import_meta_graph(meta_path, input_map={'IteratorGetNext:0': input_tensor})
        
        # 恢复模型权重
        saver.restore(sess, checkpoint_path)
        
        # 获取当前默认图
        graph = tf.get_default_graph()
        
        # 定义输出节点列表
        output_nodes = [
            graph.get_tensor_by_name('digit1/dense/BiasAdd:0'),  # 第一位数字的logits
            graph.get_tensor_by_name('digit2/dense/BiasAdd:0'),  # 第二位数字的logits
            graph.get_tensor_by_name('digit3/dense/BiasAdd:0'),  # 第三位数字的logits
            graph.get_tensor_by_name('digit4/dense/BiasAdd:0'),  # 第四位数字的logits
            graph.get_tensor_by_name('digit5/dense/BiasAdd:0'),  # 第五位数字的logits
            graph.get_tensor_by_name('digit_length/dense/BiasAdd:0')  # 数字长度的logits
        ]
        
        # 将模型转换为冻结图（将变量转换为常量）
        frozen_graph_def = tf.graph_util.convert_variables_to_constants(
            sess,  # 当前会话
            graph.as_graph_def(),  # 图定义
            [node.op.name for node in output_nodes]  # 输出节点名称列表
        )
        
        # 使用tf2onnx将冻结图转换为ONNX格式
        onnx_model = tf2onnx.tfonnx.process_tf_graph(
            frozen_graph_def,  # 冻结图定义
            input_names=['input_image:0'],  # 输入节点名称
            output_names=[node.name for node in output_nodes],  # 输出节点名称
            opset=13  # ONNX操作集版本
        )
        
        # 保存ONNX模型
        output_path = './model.onnx'
        with open(output_path, 'wb') as f:
            f.write(onnx_model[0].SerializeToString())
        
        print(f"ONNX模型转换成功，保存为 {output_path}")


if __name__ == "__main__":
    # 执行模型转换
    convert_tf_to_onnx_simple()