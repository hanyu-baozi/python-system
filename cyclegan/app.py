from flask import Flask, render_template, request, send_from_directory
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import uuid

app = Flask(__name__)

# 配置上传文件夹
UPLOAD_FOLDER = 'web/static/uploads'
RESULT_FOLDER = 'web/static/results'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# 加载预训练模型
model_path = 'models/generator_g_final.h5'
print(f"正在加载模型: {model_path}")
if os.path.exists(model_path):
    generator_g = tf.keras.models.load_model(model_path, compile=False)
    print("模型加载成功")
else:
    raise Exception(f"没有找到预训练模型: {model_path}")

# 图像处理函数
def process_image(image_path):
    img = load_img(image_path, target_size=(256, 256))
    img_array = img_to_array(img)
    img_array = (img_array - 127.5) / 127.5  # 归一化到 [-1, 1]
    img_array = np.expand_dims(img_array, axis=0)  # 添加批量维度
    return img_array

def save_image(img_array, save_path):
    img_array = img_array * 0.5 + 0.5  # 从 [-1, 1] 转换到 [0, 1]
    img_array = np.squeeze(img_array)  # 移除批量维度
    tf.keras.preprocessing.image.save_img(save_path, img_array)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return 'No file part'
    
    file = request.files['file']
    if file.filename == '':
        return 'No selected file'
    
    if file:
        # 生成唯一文件名
        filename = str(uuid.uuid4()) + '.jpg'
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        result_path = os.path.join(app.config['RESULT_FOLDER'], filename)
        
        # 保存上传的图像
        file.save(upload_path)
        
        # 使用预训练模型进行风格转换
        img_array = process_image(upload_path)
        generated_image = generator_g.predict(img_array)
        save_image(generated_image, result_path)
        
        return render_template('index.html', 
                            uploaded_image=filename, 
                            result_image=filename)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/results/<filename>')
def result_file(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)