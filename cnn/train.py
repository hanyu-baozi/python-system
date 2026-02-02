# 导入必要的库
import os
from datetime import datetime
import time
import tensorflow.compat.v1 as tf
# 禁用TensorFlow 2.x行为，确保使用1.x API
tf.disable_v2_behavior()
from meta import Meta  # 导入Meta类，用于处理元数据
from donkey import Donkey  # 导入Donkey类，用于构建数据批次
from model import Model  # 导入Model类，用于定义模型结构
from evaluator import Evaluator  # 导入Evaluator类，用于模型评估

# 定义命令行参数
tf.app.flags.DEFINE_string('data_dir', './data', 'Directory to read TFRecords files')  # TFRecords数据文件目录
tf.app.flags.DEFINE_string('train_logdir', './logs/train', 'Directory to write training logs')  # 训练日志输出目录
tf.app.flags.DEFINE_string('restore_checkpoint', None,
                           'Path to restore checkpoint (without postfix), e.g. ./logs/train/model.ckpt-100')  # 恢复模型检查点路径
tf.app.flags.DEFINE_integer('batch_size', 32, 'Default 32')  # 训练批次大小
tf.app.flags.DEFINE_float('learning_rate', 1e-2, 'Default 1e-2')  # 初始学习率
tf.app.flags.DEFINE_integer('patience', 100, 'Default 100, set -1 to train infinitely')  # 早停耐心值
tf.app.flags.DEFINE_integer('decay_steps', 10000, 'Default 10000')  # 学习率衰减步数
tf.app.flags.DEFINE_float('decay_rate', 0.9, 'Default 0.9')  # 学习率衰减率
FLAGS = tf.app.flags.FLAGS  # 获取命令行参数



def _train(path_to_train_tfrecords_file, num_train_examples, path_to_val_tfrecords_file, num_val_examples,
           path_to_train_log_dir, path_to_restore_checkpoint_file, training_options):
    """
    训练函数：执行模型训练的完整流程
    
    参数：
    path_to_train_tfrecords_file - 训练集TFRecords文件路径
    num_train_examples - 训练集样本数量
    path_to_val_tfrecords_file - 验证集TFRecords文件路径
    num_val_examples - 验证集样本数量
    path_to_train_log_dir - 训练日志输出目录
    path_to_restore_checkpoint_file - 恢复模型检查点路径
    training_options - 训练选项字典，包含batch_size、learning_rate、patience、decay_steps、decay_rate等
    """
    batch_size = training_options['batch_size']  # 批次大小
    initial_patience = training_options['patience']  # 初始耐心值
    num_steps_to_show_loss = 100  # 显示损失的步数间隔
    num_steps_to_check = 1000  # 验证模型的步数间隔

    # 创建新的计算图
    with tf.Graph().as_default():
        # 构建训练数据批次
        image_batch, length_batch, digits_batch = Donkey.build_batch(path_to_train_tfrecords_file,
                                                                     num_examples=num_train_examples,
                                                                     batch_size=batch_size,
                                                                     shuffled=True)  # 训练时打乱数据
        
        # 模型推理，获取长度和数字的logits，使用0.2的dropout率
        length_logtis, digits_logits = Model.inference(image_batch, drop_rate=0.2)
        # 计算损失
        loss = Model.loss(length_logtis, digits_logits, length_batch, digits_batch)

        # 创建全局步数变量
        global_step = tf.Variable(0, name='global_step', trainable=False)
        # 学习率指数衰减
        learning_rate = tf.train.exponential_decay(training_options['learning_rate'], global_step=global_step,
                                                   decay_steps=training_options['decay_steps'], decay_rate=training_options['decay_rate'], staircase=True)
        # 使用梯度下降优化器
        optimizer = tf.train.GradientDescentOptimizer(learning_rate)
        # 最小化损失，更新全局步数
        train_op = optimizer.minimize(loss, global_step=global_step)

        # 添加摘要：图像
        tf.summary.image('image', image_batch)
        # 添加摘要：损失
        tf.summary.scalar('loss', loss)
        # 添加摘要：学习率
        tf.summary.scalar('learning_rate', learning_rate)
        # 合并所有摘要
        summary = tf.summary.merge_all()

        # 创建TensorFlow会话
        with tf.Session() as sess:
            # 创建摘要写入器
            summary_writer = tf.summary.FileWriter(path_to_train_log_dir, sess.graph)
            # 创建Evaluator实例，用于验证
            evaluator = Evaluator(os.path.join(path_to_train_log_dir, 'eval/val'))

            # 初始化全局变量
            sess.run(tf.global_variables_initializer())
            # 创建协调器，用于管理线程
            coord = tf.train.Coordinator()
            # 启动队列线程
            threads = tf.train.start_queue_runners(sess=sess, coord=coord)

            # 创建模型保存器
            saver = tf.train.Saver()
            # 如果提供了恢复检查点路径，则恢复模型
            if path_to_restore_checkpoint_file is not None:
                assert tf.train.checkpoint_exists(path_to_restore_checkpoint_file), \
                    '%s not found' % path_to_restore_checkpoint_file
                saver.restore(sess, path_to_restore_checkpoint_file)
                print('Model restored from file: %s' % path_to_restore_checkpoint_file)

            print('Start training')
            patience = initial_patience  # 当前耐心值
            best_accuracy = 0.0  # 最佳验证准确率
            duration = 0.0  # 用于计算训练速度

            # 训练循环
            while True:
                start_time = time.time()
                # 执行训练步骤
                _, loss_val, summary_val, global_step_val, learning_rate_val = sess.run([train_op, loss, summary, global_step, learning_rate])
                duration += time.time() - start_time

                # 每隔num_steps_to_show_loss步显示损失和训练速度
                if global_step_val % num_steps_to_show_loss == 0:
                    examples_per_sec = batch_size * num_steps_to_show_loss / duration
                    duration = 0.0
                    print('=> %s: step %d, loss = %f (%.1f examples/sec)' % (
                        datetime.now(), global_step_val, loss_val, examples_per_sec))

                # 每隔num_steps_to_check步验证模型
                if global_step_val % num_steps_to_check != 0:
                    continue

                # 写入摘要
                summary_writer.add_summary(summary_val, global_step=global_step_val)

                # 在验证集上评估模型
                print('=> Evaluating on validation dataset...')
                # 保存最新模型
                path_to_latest_checkpoint_file = saver.save(sess, os.path.join(path_to_train_log_dir, 'latest.ckpt'))
                # 评估模型
                accuracy = evaluator.evaluate(path_to_latest_checkpoint_file, path_to_val_tfrecords_file,
                                              num_val_examples,
                                              global_step_val)
                print('==> accuracy = %f, best accuracy %f' % (accuracy, best_accuracy))

                # 如果当前准确率高于最佳准确率，则保存模型
                if accuracy > best_accuracy:
                    path_to_checkpoint_file = saver.save(sess, os.path.join(path_to_train_log_dir, 'model.ckpt'),
                                                         global_step=global_step_val)
                    print('=> Model saved to file: %s' % path_to_checkpoint_file)
                    patience = initial_patience  # 重置耐心值
                    best_accuracy = accuracy  # 更新最佳准确率
                else:
                    patience -= 1  # 减少耐心值

                print('=> patience = %d' % patience)
                
                # 当验证准确率达到90%时停止训练
                if accuracy >= 0.9:
                    print('=> Validation accuracy reached 90%%, stopping training...')
                    # 保存模型为h5格式
                    path_to_h5_file = os.path.join(path_to_train_log_dir, 'model.h5')
                    
                    # 使用Model类的create_keras_model方法创建Keras模型
                    keras_model = Model.create_keras_model()
                    
                    # 保存模型到h5文件
                    keras_model.save(path_to_h5_file, save_format='h5')
                    print('=> Model saved to h5 file: %s' % path_to_h5_file)
                    break
                    
                # 当耐心值为0时，停止训练（早停）
                if patience == 0:
                    break

            # 请求停止线程
            coord.request_stop()
            # 等待所有线程停止
            coord.join(threads)
            print('Finished')



def main(_):
    """
    主函数：组织整个训练流程
    """
    # 构建TFRecords文件路径
    path_to_train_tfrecords_file = os.path.join(FLAGS.data_dir, 'train.tfrecords')  # 训练集TFRecords文件
    path_to_val_tfrecords_file = os.path.join(FLAGS.data_dir, 'val.tfrecords')  # 验证集TFRecords文件
    path_to_tfrecords_meta_file = os.path.join(FLAGS.data_dir, 'meta.json')  # 元数据文件
    path_to_train_log_dir = FLAGS.train_logdir  # 训练日志目录
    path_to_restore_checkpoint_file = FLAGS.restore_checkpoint  # 恢复模型检查点路径
    
    # 构建训练选项字典
    training_options = {
        'batch_size': FLAGS.batch_size,  # 批次大小
        'learning_rate': FLAGS.learning_rate,  # 初始学习率
        'patience': FLAGS.patience,  # 早停耐心值
        'decay_steps': FLAGS.decay_steps,  # 学习率衰减步数
        'decay_rate': FLAGS.decay_rate  # 学习率衰减率
    }

    # 创建Meta实例并加载元数据
    meta = Meta()
    meta.load(path_to_tfrecords_meta_file)

    # 调用训练函数
    _train(path_to_train_tfrecords_file, meta.num_train_examples,
           path_to_val_tfrecords_file, meta.num_val_examples,
           path_to_train_log_dir, path_to_restore_checkpoint_file,
           training_options)


if __name__ == '__main__':
    # 运行主函数
    tf.app.run(main=main)
