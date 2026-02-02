# 导入必要的库
import tensorflow as tf


class Donkey(object):
    """
    Donkey类：用于数据处理和批次构建
    """
    @staticmethod
    def _preprocess(image):
        """
        图像预处理函数
        
        参数：
        image - 原始图像数据
        
        返回：
        预处理后的图像
        """
        # 将图像数据类型转换为float32
        image = tf.image.convert_image_dtype(image, dtype=tf.float32)
        # 归一化处理：将像素值从[0, 1]转换为[-1, 1]
        image = tf.multiply(tf.subtract(image, 0.5), 2)
        # 调整图像形状为[64, 64, 3]
        image = tf.reshape(image, [64, 64, 3])
        # 随机裁剪图像为[54, 54, 3]
        image = tf.image.random_crop(image, [54, 54, 3])
        return image

    @staticmethod
    def build_batch(path_to_tfrecords_file, num_examples, batch_size, shuffled):
        """
        构建数据批次
        
        参数：
        path_to_tfrecords_file - TFRecords文件路径
        num_examples - 样本总数
        batch_size - 批次大小
        shuffled - 是否打乱数据
        
        返回：
        图像批次、长度批次、数字批次
        """
        # 断言TFRecords文件存在
        assert tf.io.gfile.exists(path_to_tfrecords_file), '%s not found' % path_to_tfrecords_file

        # 定义解析函数，用于解析TFRecord中的单个样本
        def _parse_function(serialized_example):
            # 定义特征解析字典
            features = tf.io.parse_single_example(
                serialized_example,
                features={
                    'image': tf.io.FixedLenFeature([], tf.string),  # 图像数据
                    'length': tf.io.FixedLenFeature([], tf.int64),  # 数字长度
                    'digits': tf.io.FixedLenFeature([5], tf.int64)  # 5位数字标签
                })

            # 解码图像数据并进行预处理
            image = Donkey._preprocess(tf.io.decode_raw(features['image'], tf.uint8))
            # 将长度转换为int32类型
            length = tf.cast(features['length'], tf.int32)
            # 将数字转换为int32类型
            digits = tf.cast(features['digits'], tf.int32)
            return image, length, digits

        # 创建TFRecordDataset
        dataset = tf.data.TFRecordDataset([path_to_tfrecords_file])
        # 映射解析函数到数据集，使用自动调优的并行调用数量
        dataset = dataset.map(_parse_function, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        
        # 如果需要打乱数据
        if shuffled:
            # 设置缓冲区大小，用于打乱数据
            dataset = dataset.shuffle(buffer_size=int(0.4 * num_examples) + 3 * batch_size)
        
        # 批量处理数据
        dataset = dataset.batch(batch_size)
        # 重复数据集，用于训练时循环迭代
        dataset = dataset.repeat()
        # 预取数据，提高性能
        dataset = dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
        
        # 创建迭代器
        iterator = tf.compat.v1.data.make_one_shot_iterator(dataset)
        # 获取下一个批次
        image_batch, length_batch, digits_batch = iterator.get_next()
        
        return image_batch, length_batch, digits_batch
