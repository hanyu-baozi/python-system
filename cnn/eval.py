# 导入必要的库
import os
# 导入TensorFlow 1.x兼容版本
import tensorflow.compat.v1 as tf
# 禁用TensorFlow 2.x行为，确保使用1.x API
from meta import Meta  # 导入Meta类，用于处理元数据
from evaluator import Evaluator  # 导入Evaluator类，用于模型评估

tf.disable_v2_behavior()

# 定义命令行参数
tf.app.flags.DEFINE_string('data_dir', './data', 'Directory to read TFRecords files')  # TFRecords数据文件目录
tf.app.flags.DEFINE_string('checkpoint_dir', './logs/train', 'Directory to read checkpoint files')  # 模型检查点文件目录
tf.app.flags.DEFINE_string('eval_logdir', './logs/eval', 'Directory to write evaluation logs')  # 评估日志输出目录
FLAGS = tf.app.flags.FLAGS  # 获取命令行参数


def _eval(path_to_checkpoint_dir, path_to_eval_tfrecords_file, num_eval_examples, path_to_eval_log_dir):
    """
    评估函数：对指定的TFRecords文件和检查点进行模型评估
    
    参数：
    path_to_checkpoint_dir - 模型检查点目录路径
    path_to_eval_tfrecords_file - 待评估的TFRecords文件路径
    num_eval_examples - 评估样本数量
    path_to_eval_log_dir - 评估日志保存目录
    """
    # 创建Evaluator实例
    evaluator = Evaluator(path_to_eval_log_dir)

    # 获取所有模型检查点路径
    checkpoint_paths = tf.train.get_checkpoint_state(path_to_checkpoint_dir).all_model_checkpoint_paths
    
    # 遍历所有检查点，提取全局步数和检查点路径
    for global_step, path_to_checkpoint in [(path.split('-')[-1], path) for path in checkpoint_paths]:
        try:
            # 将全局步数转换为整数
            global_step_val = int(global_step)
        except ValueError:
            # 如果转换失败，跳过当前检查点
            continue

        # 执行模型评估，获取准确率
        accuracy = evaluator.evaluate(path_to_checkpoint, path_to_eval_tfrecords_file, num_eval_examples,
                                      global_step_val)
        # 打印评估结果
        print('Evaluate %s on %s, accuracy = %f' % (path_to_checkpoint, path_to_eval_tfrecords_file, accuracy))


def main(_):
    """
    主函数：组织整个评估流程
    """
    # 构建各种TFRecords文件路径
    path_to_train_tfrecords_file = os.path.join(FLAGS.data_dir, 'train.tfrecords')  # 训练集TFRecords文件
    path_to_val_tfrecords_file = os.path.join(FLAGS.data_dir, 'val.tfrecords')  # 验证集TFRecords文件
    path_to_test_tfrecords_file = os.path.join(FLAGS.data_dir, 'test.tfrecords')  # 测试集TFRecords文件
    path_to_tfrecords_meta_file = os.path.join(FLAGS.data_dir, 'meta.json')  # 元数据文件
    path_to_checkpoint_dir = FLAGS.checkpoint_dir  # 模型检查点目录

    # 构建评估日志输出目录
    path_to_train_eval_log_dir = os.path.join(FLAGS.eval_logdir, 'train')  # 训练集评估日志目录
    path_to_val_eval_log_dir = os.path.join(FLAGS.eval_logdir, 'val')  # 验证集评估日志目录
    path_to_test_eval_log_dir = os.path.join(FLAGS.eval_logdir, 'test')  # 测试集评估日志目录

    # 创建Meta实例并加载元数据
    meta = Meta()
    meta.load(path_to_tfrecords_meta_file)

    # 分别对训练集、验证集和测试集进行评估
    _eval(path_to_checkpoint_dir, path_to_train_tfrecords_file, meta.num_train_examples, path_to_train_eval_log_dir)
    _eval(path_to_checkpoint_dir, path_to_val_tfrecords_file, meta.num_val_examples, path_to_val_eval_log_dir)
    _eval(path_to_checkpoint_dir, path_to_test_tfrecords_file, meta.num_test_examples, path_to_test_eval_log_dir)


if __name__ == '__main__':
    # 运行主函数
    tf.app.run(main=main)
