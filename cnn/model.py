# 导入必要的库
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()  # 禁用TensorFlow 2.x行为，确保使用1.x API
import numpy as np


class Model(object):
    """
    Model类：定义CNN模型结构，用于识别图像中的数字序列
    """

    @staticmethod
    def inference(x, drop_rate):
        """
        推理函数：定义模型的前向传播过程
        
        参数：
        x - 输入图像张量，形状为[batch_size, 54, 54, 3]
        drop_rate - Dropout率，用于防止过拟合
        
        返回：
        length - 数字长度的logits，形状为[batch_size, 7]
        digits_logits - 每个位置数字的logits，形状为[batch_size, 5, 11]
        """
        # 使用 TensorFlow 1.x 风格的 API，确保兼容性
        # 第一层卷积：5x5卷积核，48个输出通道，使用same padding
        with tf.variable_scope('hidden1'):
            conv = tf.layers.conv2d(x, filters=48, kernel_size=[5, 5], padding='same')  # 卷积操作
            norm = tf.layers.batch_normalization(conv)  # 批归一化
            activation = tf.nn.relu(norm)  # ReLU激活函数
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')  # 最大池化，步长2
            dropout = tf.layers.dropout(pool, rate=drop_rate)  # Dropout操作
            hidden1 = dropout

        # 第二层卷积：5x5卷积核，64个输出通道
        with tf.variable_scope('hidden2'):
            conv = tf.layers.conv2d(hidden1, filters=64, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')  # 最大池化，步长1
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden2 = dropout

        # 第三层卷积：5x5卷积核，128个输出通道
        with tf.variable_scope('hidden3'):
            conv = tf.layers.conv2d(hidden2, filters=128, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')  # 最大池化，步长2
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden3 = dropout

        # 第四层卷积：5x5卷积核，160个输出通道
        with tf.variable_scope('hidden4'):
            conv = tf.layers.conv2d(hidden3, filters=160, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')  # 最大池化，步长1
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden4 = dropout

        # 第五层卷积：5x5卷积核，192个输出通道
        with tf.variable_scope('hidden5'):
            conv = tf.layers.conv2d(hidden4, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')  # 最大池化，步长2
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden5 = dropout

        # 第六层卷积：5x5卷积核，192个输出通道
        with tf.variable_scope('hidden6'):
            conv = tf.layers.conv2d(hidden5, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')  # 最大池化，步长1
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden6 = dropout

        # 第七层卷积：5x5卷积核，192个输出通道
        with tf.variable_scope('hidden7'):
            conv = tf.layers.conv2d(hidden6, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=2, padding='same')  # 最大池化，步长2
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden7 = dropout

        # 第八层卷积：5x5卷积核，192个输出通道
        with tf.variable_scope('hidden8'):
            conv = tf.layers.conv2d(hidden7, filters=192, kernel_size=[5, 5], padding='same')
            norm = tf.layers.batch_normalization(conv)
            activation = tf.nn.relu(norm)
            pool = tf.layers.max_pooling2d(activation, pool_size=[2, 2], strides=1, padding='same')  # 最大池化，步长1
            dropout = tf.layers.dropout(pool, rate=drop_rate)
            hidden8 = dropout

        # 展平操作：将卷积层输出的4x4x192特征图展平为3072维向量
        # 恢复原始Reshape操作，与checkpoint匹配
        # 原始模型设计时使用的是4*4*192=3072个特征
        flatten = tf.reshape(hidden8, [-1, 4 * 4 * 192])

        # 第九层全连接：3072个神经元，ReLU激活函数
        with tf.variable_scope('hidden9'):
            dense = tf.layers.dense(flatten, units=3072, activation=tf.nn.relu)
            hidden9 = dense

        # 第十层全连接：3072个神经元，ReLU激活函数
        with tf.variable_scope('hidden10'):
            dense = tf.layers.dense(hidden9, units=3072, activation=tf.nn.relu)
            hidden10 = dense

        # 数字长度预测：7个输出神经元（表示0-6位数字）
        with tf.variable_scope('digit_length'):
            dense = tf.layers.dense(hidden10, units=7)
            length = dense

        # 第一位数字预测：11个输出神经元（表示0-9和无数字）
        with tf.variable_scope('digit1'):
            dense = tf.layers.dense(hidden10, units=11)
            digit1 = dense

        # 第二位数字预测：11个输出神经元
        with tf.variable_scope('digit2'):
            dense = tf.layers.dense(hidden10, units=11)
            digit2 = dense

        # 第三位数字预测：11个输出神经元
        with tf.variable_scope('digit3'):
            dense = tf.layers.dense(hidden10, units=11)
            digit3 = dense

        # 第四位数字预测：11个输出神经元
        with tf.variable_scope('digit4'):
            dense = tf.layers.dense(hidden10, units=11)
            digit4 = dense

        # 第五位数字预测：11个输出神经元
        with tf.variable_scope('digit5'):
            dense = tf.layers.dense(hidden10, units=11)
            digit5 = dense

        # 将每个位置的数字预测结果堆叠起来
        digits_logits = tf.stack([digit1, digit2, digit3, digit4, digit5], axis=1)
        return length, digits_logits

    @staticmethod
    def loss(length_logits, digits_logits, length_labels, digits_labels):
        """
        损失函数：计算模型的总损失
        
        参数：
        length_logits - 数字长度的logits，形状为[batch_size, 7]
        digits_logits - 每个位置数字的logits，形状为[batch_size, 5, 11]
        length_labels - 真实的数字长度，形状为[batch_size]
        digits_labels - 真实的每个位置数字，形状为[batch_size, 5]
        
        返回：
        total_loss - 模型的总损失
        """
        # 使用 TensorFlow 1.x 风格的损失函数
        # 数字长度损失：使用稀疏softmax交叉熵
        length_loss = tf.losses.sparse_softmax_cross_entropy(labels=length_labels, logits=length_logits)
        
        # 每个位置数字的损失
        digit_losses = []
        for i in range(5):
            digit_loss = tf.losses.sparse_softmax_cross_entropy(labels=digits_labels[:, i], logits=digits_logits[:, i, :])
            digit_losses.append(digit_loss)
        
        # 总损失：长度损失加上所有位置数字损失的和
        total_loss = length_loss + tf.reduce_sum(digit_losses)
        return total_loss
    
    @staticmethod
    def create_keras_model(input_shape=(54, 54, 3)):
        """
        创建Keras模型包装器，用于保存为h5格式
        
        参数：
        input_shape - 输入图像的形状，默认为(54, 54, 3)
        
        返回：
        Keras模型实例
        """
        import tensorflow.compat.v1 as tf
        import tensorflow.keras as keras
        from tensorflow.keras import layers
        
        # 直接在当前图中创建模型，避免图上下文问题
        # 创建输入张量
        inputs = keras.Input(shape=input_shape)
        
        # 直接使用Keras层构建模型，避免使用legacy tf.layers.*
        x = tf.cast(inputs, tf.float32)
        
        # hidden1 - 输入: (54,54,3) -> 输出: (27,27,48)
        x = layers.Conv2D(48, (5, 5), padding='same')(x)  # 5x5卷积，48个输出通道
        x = layers.BatchNormalization()(x)  # 批归一化
        x = layers.Activation('relu')(x)  # ReLU激活
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)  # 最大池化，步长2
        x = layers.Dropout(0.0)(x)  # Dropout率0.0
        
        # hidden2 - 输出: (27,27,64)  (步长1，保持尺寸)
        x = layers.Conv2D(64, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)  # 最大池化，步长1
        x = layers.Dropout(0.0)(x)
        
        # hidden3 - 输出: (14,14,128)
        x = layers.Conv2D(128, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)  # 最大池化，步长2
        x = layers.Dropout(0.0)(x)
        
        # hidden4 - 输出: (14,14,160)  (步长1，保持尺寸)
        x = layers.Conv2D(160, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)  # 最大池化，步长1
        x = layers.Dropout(0.0)(x)
        
        # hidden5 - 输出: (7,7,192)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding='same')(x)  # 最大池化，步长2
        x = layers.Dropout(0.0)(x)
        
        # hidden6 - 输出: (7,7,192)  (步长1，保持尺寸)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)  # 最大池化，步长1
        x = layers.Dropout(0.0)(x)
        
        # hidden7 - 输出: (7,7,192)  (步长1，保持尺寸 - 原始模型此处步长为2但有padding)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        # 关键调整：步长改为1，保持尺寸为4x4
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)  # 最大池化，步长1
        x = layers.Dropout(0.0)(x)
        
        # hidden8 - 输出: (4,4,192)  (步长1，保持尺寸)
        x = layers.Conv2D(192, (5, 5), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), strides=1, padding='same')(x)  # 最大池化，步长1
        x = layers.Dropout(0.0)(x)
        
        # 展平操作：将4x4x192特征图展平为3072维向量
        x = layers.Flatten()(x)
        
        # hidden9 - 全连接层，3072个神经元
        x = layers.Dense(3072, activation='relu')(x)
        
        # hidden10 - 全连接层，3072个神经元
        x = layers.Dense(3072, activation='relu')(x)
        
        # digit_length - 数字长度预测，7个输出神经元
        length_logits = layers.Dense(7)(x)
        
        # digits - 每个位置数字预测，每个位置11个输出神经元
        digit1 = layers.Dense(11)(x)  # 第一位数字
        digit2 = layers.Dense(11)(x)  # 第二位数字
        digit3 = layers.Dense(11)(x)  # 第三位数字
        digit4 = layers.Dense(11)(x)  # 第四位数字
        digit5 = layers.Dense(11)(x)  # 第五位数字
        digits_logits = tf.stack([digit1, digit2, digit3, digit4, digit5], axis=1)  # 堆叠所有位置的数字预测
        
        # 创建Keras模型
        model = keras.Model(inputs=inputs, outputs=[length_logits, digits_logits])
        
        return model
