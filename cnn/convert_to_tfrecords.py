# 导入必要的库
import os
import numpy as np
import h5py
import random
from PIL import Image
import tensorflow as tf
from meta import Meta  # 导入Meta类，用于处理元数据

# 定义命令行参数
tf.compat.v1.app.flags.DEFINE_string('data_dir', './data',
                           'Directory to SVHN (format 1) folders and write the converted files')  # SVHN数据集目录和转换后文件输出目录
FLAGS = tf.compat.v1.app.flags.FLAGS  # 获取命令行参数


class ExampleReader(object):
    """
    ExampleReader类：用于读取和转换SVHN数据集样本为TFRecord格式
    """
    def __init__(self, path_to_image_files):
        """
        初始化函数
        
        参数：
        path_to_image_files - 图像文件路径列表
        """
        self._path_to_image_files = path_to_image_files  # 图像文件路径列表
        self._num_examples = len(self._path_to_image_files)  # 样本总数
        self._example_pointer = 0  # 当前处理的样本指针

    @staticmethod
    def _get_attrs(digit_struct_mat_file, index):
        """
        从digitStruct.mat文件中获取指定索引图像的属性
        
        参数：
        digit_struct_mat_file - digitStruct.mat文件句柄
        index - 图像索引
        
        返回：
        包含label, left, top, width和height的字典，每个键包含多个值
        """
        attrs = {}
        f = digit_struct_mat_file
        item = f['digitStruct']['bbox'][index].item()
        for key in ['label', 'left', 'top', 'width', 'height']:
            attr = f[item][key]
            if len(attr) > 1:
                values = []
                for i in range(len(attr)):
                    # 处理h5py 2.x和3.x API差异
                    if hasattr(attr, 'value'):
                        ref = attr.value[i].item()
                    else:
                        ref = attr[i].item()
                    if hasattr(f[ref], 'value'):
                        values.append(f[ref].value[0][0])
                    else:
                        values.append(f[ref][0][0])
            else:
                if hasattr(attr, 'value'):
                    values = [attr.value[0][0]]
                else:
                    values = [attr[0][0]]
            attrs[key] = values
        return attrs

    @staticmethod
    def _preprocess(image, bbox_left, bbox_top, bbox_width, bbox_height):
        """
        图像预处理：裁剪和调整大小
        
        参数：
        image - PIL图像对象
        bbox_left - 边界框左坐标
        bbox_top - 边界框上坐标
        bbox_width - 边界框宽度
        bbox_height - 边界框高度
        
        返回：
        预处理后的图像
        """
        # 计算裁剪区域（在边界框基础上向外扩展15%）
        cropped_left, cropped_top, cropped_width, cropped_height = (int(round(bbox_left - 0.15 * bbox_width)),
                                                                    int(round(bbox_top - 0.15 * bbox_height)),
                                                                    int(round(bbox_width * 1.3)),
                                                                    int(round(bbox_height * 1.3)))
        # 裁剪图像
        image = image.crop([cropped_left, cropped_top, cropped_left + cropped_width, cropped_top + cropped_height])
        # 调整图像大小为64x64
        image = image.resize([64, 64])
        return image

    @staticmethod
    def _int64_feature(value):
        """
        将值转换为tf.train.Feature的int64类型
        
        参数：
        value - 要转换的值
        
        返回：
        tf.train.Feature对象
        """
        return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

    @staticmethod
    def _float_feature(value):
        """
        将值转换为tf.train.Feature的float类型
        
        参数：
        value - 要转换的值
        
        返回：
        tf.train.Feature对象
        """
        return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

    @staticmethod
    def _bytes_feature(value):
        """
        将值转换为tf.train.Feature的bytes类型
        
        参数：
        value - 要转换的值
        
        返回：
        tf.train.Feature对象
        """
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

    def read_and_convert(self, digit_struct_mat_file):
        """
        读取并转换样本为TFRecord格式的Example对象
        
        参数：
        digit_struct_mat_file - digitStruct.mat文件句柄
        
        返回：
        TFRecord Example对象，如果没有可用数据则返回None
        """
        # 检查是否已处理完所有样本
        if self._example_pointer == self._num_examples:
            return None
        # 获取当前样本的图像文件路径
        path_to_image_file = self._path_to_image_files[self._example_pointer]
        # 从文件名中提取索引（文件名格式为"索引.png"）
        index = int(os.path.basename(path_to_image_file).split('.')[0]) - 1
        # 更新样本指针
        self._example_pointer += 1

        # 获取样本属性
        attrs = ExampleReader._get_attrs(digit_struct_mat_file, index)
        label_of_digits = attrs['label']  # 数字标签列表
        length = len(label_of_digits)  # 数字长度
        # 跳过长度超过5的样本
        if length > 5:
            return self.read_and_convert(digit_struct_mat_file)

        # 初始化数字数组，10表示无数字
        digits = [10, 10, 10, 10, 10]
        # 将标签转换为数字，标签10表示数字0
        for idx, label_of_digit in enumerate(label_of_digits):
            digits[idx] = int(label_of_digit if label_of_digit != 10 else 0)

        # 将属性转换为整数列表
        attrs_left, attrs_top, attrs_width, attrs_height = map(lambda x: [int(i) for i in x], [attrs['left'], attrs['top'], attrs['width'], attrs['height']])
        # 计算边界框的最小左坐标、最小上坐标、最大右坐标和最大下坐标
        min_left, min_top, max_right, max_bottom = (min(attrs_left),
                                                    min(attrs_top),
                                                    max(map(lambda x, y: x + y, attrs_left, attrs_width)),
                                                    max(map(lambda x, y: x + y, attrs_top, attrs_height)))
        # 计算中心点和最大边长
        center_x, center_y, max_side = ((min_left + max_right) / 2.0,
                                        (min_top + max_bottom) / 2.0,
                                        max(max_right - min_left, max_bottom - min_top))
        # 计算正方形边界框
        bbox_left, bbox_top, bbox_width, bbox_height = (center_x - max_side / 2.0,
                                                        center_y - max_side / 2.0,
                                                        max_side,
                                                        max_side)
        # 打开图像文件并进行预处理，然后转换为字节数组
        image = np.array(ExampleReader._preprocess(Image.open(path_to_image_file), bbox_left, bbox_top, bbox_width, bbox_height)).tobytes()

        # 创建TFRecord Example对象
        example = tf.train.Example(features=tf.train.Features(feature={
            'image': ExampleReader._bytes_feature(image),  # 图像数据
            'length': ExampleReader._int64_feature(length),  # 数字长度
            'digits': tf.train.Feature(int64_list=tf.train.Int64List(value=digits))  # 数字标签数组
        }))
        return example


def convert_to_tfrecords(path_to_dataset_dir_and_digit_struct_mat_file_tuples,
                         path_to_tfrecords_files, choose_writer_callback):
    """
    将SVHN数据集转换为TFRecord格式
    
    参数：
    path_to_dataset_dir_and_digit_struct_mat_file_tuples - 包含数据集目录和digitStruct.mat文件路径的元组列表
    path_to_tfrecords_files - TFRecord文件路径列表
    choose_writer_callback - 选择写入器的回调函数
    
    返回：
    每个TFRecord文件中的样本数量列表
    """
    num_examples = []  # 每个TFRecord文件的样本数量
    writers = []  # TFRecord写入器列表

    # 初始化写入器
    for path_to_tfrecords_file in path_to_tfrecords_files:
        num_examples.append(0)
        writers.append(tf.io.TFRecordWriter(path_to_tfrecords_file))

    # 处理每个数据集
    for path_to_dataset_dir, path_to_digit_struct_mat_file in path_to_dataset_dir_and_digit_struct_mat_file_tuples:
        # 获取所有图像文件路径
        path_to_image_files = tf.io.gfile.glob(os.path.join(path_to_dataset_dir, '*.png'))
        total_files = len(path_to_image_files)
        print('%d files found in %s' % (total_files, path_to_dataset_dir))

        # 打开digitStruct.mat文件
        with h5py.File(path_to_digit_struct_mat_file, 'r') as digit_struct_mat_file:
            # 创建ExampleReader实例
            example_reader = ExampleReader(path_to_image_files)
            # 遍历所有图像文件
            for index, path_to_image_file in enumerate(path_to_image_files):
                print('(%d/%d) processing %s' % (index + 1, total_files, path_to_image_file))

                try:
                    # 读取并转换样本
                    example = example_reader.read_and_convert(digit_struct_mat_file)
                    if example is None:
                        break

                    # 选择写入器
                    idx = choose_writer_callback(path_to_tfrecords_files)
                    # 写入TFRecord文件
                    writers[idx].write(example.SerializeToString())
                    # 更新样本数量
                    num_examples[idx] += 1
                except Exception as e:
                    print('Error processing %s: %s' % (path_to_image_file, str(e)))
                    continue

    # 关闭所有写入器
    for writer in writers:
        writer.close()

    return num_examples


def create_tfrecords_meta_file(num_train_examples, num_val_examples, num_test_examples,
                               path_to_tfrecords_meta_file):
    """
    创建TFRecord元数据文件
    
    参数：
    num_train_examples - 训练集样本数量
    num_val_examples - 验证集样本数量
    num_test_examples - 测试集样本数量
    path_to_tfrecords_meta_file - 元数据文件路径
    """
    print('Saving meta file to %s...' % path_to_tfrecords_meta_file)
    # 创建Meta实例
    meta = Meta()
    # 设置样本数量
    meta.num_train_examples = num_train_examples
    meta.num_val_examples = num_val_examples
    meta.num_test_examples = num_test_examples
    # 保存元数据
    meta.save(path_to_tfrecords_meta_file)


def main(_):
    """
    主函数：组织整个转换流程
    """
    # 构建数据集目录路径
    path_to_train_dir = os.path.join(FLAGS.data_dir, 'train')
    path_to_test_dir = os.path.join(FLAGS.data_dir, 'test')
    path_to_extra_dir = os.path.join(FLAGS.data_dir, 'extra')
    # 构建digitStruct.mat文件路径
    path_to_train_digit_struct_mat_file = os.path.join(path_to_train_dir, 'digitStruct.mat')
    path_to_test_digit_struct_mat_file = os.path.join(path_to_test_dir, 'digitStruct.mat')
    path_to_extra_digit_struct_mat_file = os.path.join(path_to_extra_dir, 'digitStruct.mat')

    # 构建TFRecord文件路径
    path_to_train_tfrecords_file = os.path.join(FLAGS.data_dir, 'train.tfrecords')
    path_to_val_tfrecords_file = os.path.join(FLAGS.data_dir, 'val.tfrecords')
    path_to_test_tfrecords_file = os.path.join(FLAGS.data_dir, 'test.tfrecords')
    # 构建元数据文件路径
    path_to_tfrecords_meta_file = os.path.join(FLAGS.data_dir, 'meta.json')

    # 删除已存在的TFRecord文件
    for path_to_file in [path_to_train_tfrecords_file, path_to_val_tfrecords_file, path_to_test_tfrecords_file]:
        if os.path.exists(path_to_file):
            print('Removing existing file:', path_to_file)
            os.remove(path_to_file)

    # 处理训练和验证数据（从训练集和extra集中按照9:1比例划分）
    print('Processing training and validation data...')
    [num_train_examples, num_val_examples] = convert_to_tfrecords([(path_to_train_dir, path_to_train_digit_struct_mat_file),
                                                                   (path_to_extra_dir, path_to_extra_digit_struct_mat_file)],
                                                                  [path_to_train_tfrecords_file, path_to_val_tfrecords_file],
                                                                  lambda paths: 0 if random.random() > 0.1 else 1)
    # 处理测试数据
    print('Processing test data...')
    [num_test_examples] = convert_to_tfrecords([(path_to_test_dir, path_to_test_digit_struct_mat_file)],
                                               [path_to_test_tfrecords_file],
                                               lambda paths: 0)

    # 创建元数据文件
    create_tfrecords_meta_file(num_train_examples, num_val_examples, num_test_examples,
                               path_to_tfrecords_meta_file)

    print('Done')


if __name__ == '__main__':
    # 运行主函数
    tf.compat.v1.app.run(main=main)
