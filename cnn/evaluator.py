# 导入必要的库
import tensorflow.compat.v1 as tf
# 禁用TensorFlow 2.x行为，确保使用1.x API
tf.disable_v2_behavior()
from donkey import Donkey  # 导入Donkey类，用于构建数据批次
from model import Model  # 导入Model类，用于模型推理


class Evaluator(object):
    """
    评估器类：用于评估训练好的模型性能
    """
    def __init__(self, path_to_eval_log_dir):
        """
        初始化函数
        
        参数：
        path_to_eval_log_dir - 评估日志保存目录
        """
        # 创建摘要写入器，用于保存评估日志
        self.summary_writer = tf.summary.FileWriter(path_to_eval_log_dir)

    def evaluate(self, path_to_checkpoint, path_to_tfrecords_file, num_examples, global_step):
        """
        评估模型性能
        
        参数：
        path_to_checkpoint - 模型检查点文件路径
        path_to_tfrecords_file - 待评估的TFRecords文件路径
        num_examples - 评估样本数量
        global_step - 当前评估的全局步数
        
        返回：
        模型准确率
        """
        batch_size = 128  # 评估批次大小
        num_batches = int(num_examples / batch_size)  # 批次数
        needs_include_length = False  # 是否需要包含数字长度作为预测结果的一部分

        # 创建新的计算图
        with tf.Graph().as_default():
            # 构建数据批次
            image_batch, length_batch, digits_batch = Donkey.build_batch(path_to_tfrecords_file,
                                                                         num_examples=num_examples,
                                                                         batch_size=batch_size,
                                                                         shuffled=False)  # 评估时不打乱数据
            
            # 模型推理，获取长度和数字的logits
            length_logits, digits_logits = Model.inference(image_batch, drop_rate=0.0)  # 评估时不使用dropout
            
            # 获取预测结果：长度预测
            length_predictions = tf.argmax(length_logits, axis=1)
            # 获取预测结果：数字预测（每个位置的数字）
            digits_predictions = tf.argmax(digits_logits, axis=2)

            # 根据是否需要包含长度，构建标签和预测结果
            if needs_include_length:
                # 包含长度：将长度和数字拼接
                labels = tf.concat([tf.reshape(length_batch, [-1, 1]), digits_batch], axis=1)
                predictions = tf.concat([tf.reshape(length_predictions, [-1, 1]), digits_predictions], axis=1)
            else:
                # 不包含长度：只使用数字
                labels = digits_batch
                predictions = digits_predictions

            # 将标签转换为字符串（用于计算准确率）
            labels_string = tf.strings.reduce_join(tf.as_string(labels), axis=1)
            # 将预测结果转换为字符串
            predictions_string = tf.strings.reduce_join(tf.as_string(predictions), axis=1)

            # 计算准确率
            accuracy, update_accuracy = tf.metrics.accuracy(
                labels=labels_string,
                predictions=predictions_string
            )

            # 添加摘要：图像
            tf.summary.image('image', image_batch)
            # 添加摘要：准确率
            tf.summary.scalar('accuracy', accuracy)
            # 添加摘要：可训练变量的直方图
            tf.summary.histogram('variables',
                                 tf.concat([tf.reshape(var, [-1]) for var in tf.trainable_variables()], axis=0))
            # 合并所有摘要
            summary = tf.summary.merge_all()

            # 创建会话
            with tf.Session() as sess:
                # 初始化全局变量和局部变量
                sess.run([tf.global_variables_initializer(), tf.local_variables_initializer()])
                # 创建协调器，用于管理线程
                coord = tf.train.Coordinator()
                # 启动队列线程
                threads = tf.train.start_queue_runners(sess=sess, coord=coord)

                # 创建恢复器，用于加载模型检查点
                restorer = tf.train.Saver()
                # 恢复模型参数
                restorer.restore(sess, path_to_checkpoint)

                # 遍历所有批次，更新准确率
                for _ in range(num_batches):
                    sess.run(update_accuracy)

                # 获取最终准确率和摘要
                accuracy_val, summary_val = sess.run([accuracy, summary])
                # 写入摘要
                self.summary_writer.add_summary(summary_val, global_step=global_step)

                # 请求停止线程
                coord.request_stop()
                # 等待所有线程停止
                coord.join(threads)

        # 返回准确率
        return accuracy_val
