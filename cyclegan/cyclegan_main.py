import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import plot_model
import datetime
import glob

# 设置GPU内存增长
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# 超参数设置
IMG_HEIGHT = 256
IMG_WIDTH = 256
CHANNELS = 3
BATCH_SIZE = 1
EPOCHS = 200  # 增加训练轮数
LAMBDA_CYCLE = 10.0
LAMBDA_IDENTITY = 0.5
LEARNING_RATE = 2e-4

# 数据路径
DATASET_PATH = 'vangogh2photo'
TEST_A_PATH = os.path.join(DATASET_PATH, 'testA')
TEST_B_PATH = os.path.join(DATASET_PATH, 'testB')

# 创建保存模型和结果的目录
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('web/static/uploads', exist_ok=True)
os.makedirs('web/static/results', exist_ok=True)

# 定义生成器网络（确保输入输出尺寸相同）
def build_generator():
    def conv_block(inputs, filters, kernel_size=3, strides=2, activation='relu', batch_norm=True):
        x = layers.Conv2D(filters, kernel_size, strides=strides, padding='same')(inputs)
        if batch_norm:
            x = layers.BatchNormalization()(x)
        if activation == 'relu':
            x = layers.ReLU()(x)
        elif activation == 'leaky_relu':
            x = layers.LeakyReLU(alpha=0.2)(x)
        return x
    
    def deconv_block(inputs, filters, kernel_size=3, strides=2, activation='relu', batch_norm=True):
        x = layers.Conv2DTranspose(filters, kernel_size, strides=strides, padding='same')(inputs)
        if batch_norm:
            x = layers.BatchNormalization()(x)
        if activation == 'relu':
            x = layers.ReLU()(x)
        elif activation == 'leaky_relu':
            x = layers.LeakyReLU(alpha=0.2)(x)
        return x
    
    # 输入层
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS))
    
    # 下采样路径（4次下采样，每次尺寸减半：256→128→64→32→16）
    x = conv_block(inputs, 64, strides=2, activation='leaky_relu', batch_norm=False)  # 256→128
    x = conv_block(x, 128, strides=2, activation='leaky_relu')  # 128→64
    x = conv_block(x, 256, strides=2, activation='leaky_relu')  # 64→32
    x = conv_block(x, 512, strides=2, activation='leaky_relu')  # 32→16
    
    # 上采样路径（4次上采样，每次尺寸加倍：16→32→64→128→256）
    x = deconv_block(x, 256, strides=2, activation='relu')  # 16→32
    x = deconv_block(x, 128, strides=2, activation='relu')  # 32→64
    x = deconv_block(x, 64, strides=2, activation='relu')  # 64→128
    x = deconv_block(x, 64, strides=2, activation='relu')  # 128→256
    
    # 输出层（使用普通卷积，保持尺寸不变）
    outputs = layers.Conv2D(CHANNELS, 3, strides=1, padding='same', activation='tanh')(x)
    
    return Model(inputs, outputs, name='generator')

# 定义判别器网络
def build_discriminator():
    def conv_block(inputs, filters, kernel_size=4, strides=2, activation='leaky_relu', batch_norm=True):
        x = layers.Conv2D(filters, kernel_size, strides=strides, padding='same')(inputs)
        if batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        return x
    
    # 输入层
    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS))
    
    # 卷积块
    x = conv_block(inputs, 64, strides=2, activation='leaky_relu', batch_norm=False)
    x = conv_block(x, 128, strides=2, activation='leaky_relu')
    x = conv_block(x, 256, strides=2, activation='leaky_relu')
    x = conv_block(x, 512, strides=1, activation='leaky_relu')
    
    # 输出层
    outputs = layers.Conv2D(1, 4, strides=1, padding='same')(x)
    
    return Model(inputs, outputs, name='discriminator')

# 数据加载和预处理
def load_and_preprocess_image(image_path):
    img = load_img(image_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img)
    img_array = (img_array - 127.5) / 127.5  # 归一化到 [-1, 1]
    return img_array

def create_dataset(directory, batch_size=BATCH_SIZE):
    image_paths = glob.glob(os.path.join(directory, '*.jpg'))
    dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    dataset = dataset.map(lambda x: tf.numpy_function(load_and_preprocess_image, [x], tf.float32))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

# 定义损失函数
class CycleGANLoss:
    def __init__(self, lambda_cycle=LAMBDA_CYCLE, lambda_identity=LAMBDA_IDENTITY):
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    
    def discriminator_loss(self, real, generated):
        real_loss = self.bce(tf.ones_like(real), real)
        generated_loss = self.bce(tf.zeros_like(generated), generated)
        total_disc_loss = (real_loss + generated_loss) * 0.5
        return total_disc_loss
    
    def generator_loss(self, generated):
        return self.bce(tf.ones_like(generated), generated)
    
    def cycle_loss(self, real_image, cycled_image):
        loss = tf.reduce_mean(tf.abs(real_image - cycled_image))
        return self.lambda_cycle * loss
    
    def identity_loss(self, real_image, same_image):
        loss = tf.reduce_mean(tf.abs(real_image - same_image))
        return self.lambda_identity * 0.5 * loss

# 定义CycleGAN模型
class CycleGAN(Model):
    def __init__(self, generator_g, generator_f, discriminator_x, discriminator_y, loss_obj):
        super().__init__()
        self.generator_g = generator_g  # G: X -> Y
        self.generator_f = generator_f  # F: Y -> X
        self.discriminator_x = discriminator_x  # D_X: X -> real/fake
        self.discriminator_y = discriminator_y  # D_Y: Y -> real/fake
        self.loss_obj = loss_obj
    
    def compile(self, g_optimizer, f_optimizer, d_x_optimizer, d_y_optimizer):
        super().compile()
        self.g_optimizer = g_optimizer
        self.f_optimizer = f_optimizer
        self.d_x_optimizer = d_x_optimizer
        self.d_y_optimizer = d_y_optimizer
        
        self.generator_g_loss = tf.keras.metrics.Mean(name='generator_g_loss')
        self.generator_f_loss = tf.keras.metrics.Mean(name='generator_f_loss')
        self.discriminator_x_loss = tf.keras.metrics.Mean(name='discriminator_x_loss')
        self.discriminator_y_loss = tf.keras.metrics.Mean(name='discriminator_y_loss')
    
    @tf.function
    def train_step(self, batch_data):
        real_x, real_y = batch_data
        
        with tf.GradientTape(persistent=True) as tape:
            # 正向循环: X -> Y -> X
            fake_y = self.generator_g(real_x, training=True)
            cycled_x = self.generator_f(fake_y, training=True)
            
            # 反向循环: Y -> X -> Y
            fake_x = self.generator_f(real_y, training=True)
            cycled_y = self.generator_g(fake_x, training=True)
            
            # 身份映射
            same_x = self.generator_f(real_x, training=True)
            same_y = self.generator_g(real_y, training=True)
            
            # 判别器预测
            disc_real_x = self.discriminator_x(real_x, training=True)
            disc_real_y = self.discriminator_y(real_y, training=True)
            disc_fake_x = self.discriminator_x(fake_x, training=True)
            disc_fake_y = self.discriminator_y(fake_y, training=True)
            
            # 生成器损失
            gen_g_loss = self.loss_obj.generator_loss(disc_fake_y) + \
                        self.loss_obj.cycle_loss(real_x, cycled_x) + \
                        self.loss_obj.identity_loss(real_y, same_y)
            
            gen_f_loss = self.loss_obj.generator_loss(disc_fake_x) + \
                        self.loss_obj.cycle_loss(real_y, cycled_y) + \
                        self.loss_obj.identity_loss(real_x, same_x)
            
            # 判别器损失
            disc_x_loss = self.loss_obj.discriminator_loss(disc_real_x, disc_fake_x)
            disc_y_loss = self.loss_obj.discriminator_loss(disc_real_y, disc_fake_y)
        
        # 计算梯度
        generator_g_gradients = tape.gradient(gen_g_loss, self.generator_g.trainable_variables)
        generator_f_gradients = tape.gradient(gen_f_loss, self.generator_f.trainable_variables)
        discriminator_x_gradients = tape.gradient(disc_x_loss, self.discriminator_x.trainable_variables)
        discriminator_y_gradients = tape.gradient(disc_y_loss, self.discriminator_y.trainable_variables)
        
        # 应用梯度
        self.g_optimizer.apply_gradients(zip(generator_g_gradients, self.generator_g.trainable_variables))
        self.f_optimizer.apply_gradients(zip(generator_f_gradients, self.generator_f.trainable_variables))
        self.d_x_optimizer.apply_gradients(zip(discriminator_x_gradients, self.discriminator_x.trainable_variables))
        self.d_y_optimizer.apply_gradients(zip(discriminator_y_gradients, self.discriminator_y.trainable_variables))
        
        # 更新指标
        self.generator_g_loss.update_state(gen_g_loss)
        self.generator_f_loss.update_state(gen_f_loss)
        self.discriminator_x_loss.update_state(disc_x_loss)
        self.discriminator_y_loss.update_state(disc_y_loss)
        
        return {
            'gen_g_loss': self.generator_g_loss.result(),
            'gen_f_loss': self.generator_f_loss.result(),
            'disc_x_loss': self.discriminator_x_loss.result(),
            'disc_y_loss': self.discriminator_y_loss.result()
        }

# 可视化函数
def generate_and_save_images(model, epoch, test_input):
    predictions = model.generator_g(test_input)
    fig = plt.figure(figsize=(12, 6))
    
    for i in range(predictions.shape[0]):
        plt.subplot(2, 3, i*3 + 1)
        plt.imshow(test_input[i] * 0.5 + 0.5)
        plt.title('Input Image')
        plt.axis('off')
        
        plt.subplot(2, 3, i*3 + 2)
        plt.imshow(predictions[i] * 0.5 + 0.5)
        plt.title('Generated Image')
        plt.axis('off')
        
        cycled_x = model.generator_f(predictions[i:i+1])
        plt.subplot(2, 3, i*3 + 3)
        plt.imshow(cycled_x[0] * 0.5 + 0.5)
        plt.title('Cycled Image')
        plt.axis('off')
    
    plt.savefig(f'results/image_at_epoch_{epoch:04d}.png')
    plt.close()

# 主函数
def main():
    # 创建数据集
    dataset_x = create_dataset(TEST_A_PATH)
    dataset_y = create_dataset(TEST_B_PATH)
    
    # 合并数据集
    dataset = tf.data.Dataset.zip((dataset_x, dataset_y))
    
    # 构建模型
    generator_g = build_generator()  # X -> Y
    generator_f = build_generator()  # Y -> X
    discriminator_x = build_discriminator()  # 判别X域
    discriminator_y = build_discriminator()  # 判别Y域
    
    # 定义损失函数和优化器
    loss_obj = CycleGANLoss(lambda_cycle=LAMBDA_CYCLE, lambda_identity=LAMBDA_IDENTITY)
    
    g_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, beta_1=0.5)
    f_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, beta_1=0.5)
    d_x_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, beta_1=0.5)
    d_y_optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE, beta_1=0.5)
    
    # 创建CycleGAN模型
    cycle_gan_model = CycleGAN(generator_g, generator_f, discriminator_x, discriminator_y, loss_obj)
    cycle_gan_model.compile(g_optimizer, f_optimizer, d_x_optimizer, d_y_optimizer)
    
    # 创建日志记录器
    log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    # 保存测试图像用于可视化
    test_sample_x = next(iter(dataset_x.take(2)))
    
    # 训练模型
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        
        # 训练一个epoch
        cycle_gan_model.fit(dataset, epochs=1, callbacks=[tensorboard_callback])
        
        # 重置指标
        cycle_gan_model.generator_g_loss.reset_states()
        cycle_gan_model.generator_f_loss.reset_states()
        cycle_gan_model.discriminator_x_loss.reset_states()
        cycle_gan_model.discriminator_y_loss.reset_states()
        
        # 生成并保存图像
        if (epoch + 1) % 10 == 0:
            generate_and_save_images(cycle_gan_model, epoch + 1, test_sample_x)
            
            # 保存模型
            cycle_gan_model.generator_g.save(f'models/generator_g_epoch_{epoch+1}.h5')
            cycle_gan_model.generator_f.save(f'models/generator_f_epoch_{epoch+1}.h5')
            cycle_gan_model.discriminator_x.save(f'models/discriminator_x_epoch_{epoch+1}.h5')
            cycle_gan_model.discriminator_y.save(f'models/discriminator_y_epoch_{epoch+1}.h5')
    
    # 保存最终模型
    cycle_gan_model.generator_g.save('models/generator_g_final.h5')
    cycle_gan_model.generator_f.save('models/generator_f_final.h5')
    cycle_gan_model.discriminator_x.save('models/discriminator_x_final.h5')
    cycle_gan_model.discriminator_y.save('models/discriminator_y_final.h5')

if __name__ == '__main__':
    main()
