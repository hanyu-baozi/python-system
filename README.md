# Python System - 深度学习应用集合

这是一个包含多个深度学习应用的 Python 项目集合，涵盖了计算机视觉和语音处理等领域。项目主要包含以下三个部分：

*   **CNN (卷积神经网络)**: 用于图像分类任务。
*   **CycleGAN (循环生成对抗网络)**: 用于图像风格迁移。
*   **RNN (循环神经网络)**: 用于数字识别和语音识别。

## ✨ 功能特性

*   **图像分类 (CNN)**:
    *   使用 TensorFlow 构建的卷积神经网络模型。
    *   提供模型训练、评估和推理的脚本。
    *   包含一个简单的 Web 应用，用于上传图片并进行实时分类。
*   **图像风格迁移 (CycleGAN)**:
    *   基于 TensorFlow 和 Keras 实现的 CycleGAN 模型。
    *   可以实现非配对图像到图像的转换。
    *   同样提供了一个 Web 应用，用于上传图片并查看风格迁移后的效果。
*   **序列数据处理 (RNN)**:
    *   **数字识别**: 使用 RNN 模型识别手写数字。
    *   **语音识别**: 一个基础的语音识别模型。

## 📂 项目结构

```
python-system/
├── cnn/                # 卷积神经网络 (CNN) 相关代码
│   ├── web/            # CNN 的 Web 应用
│   ├── logs/           # 训练日志
│   ├── model.py        # CNN 模型定义
│   ├── train.py        # 训练脚本
│   └── ...
├── cyclegan/           # CycleGAN 相关代码
│   ├── web/            # CycleGAN 的 Web 应用
│   ├── models/         # 预训练模型
│   ├── cyclegan_main.py # CycleGAN 主要逻辑
│   └── ...
├── rnn/                # 循环神经网络 (RNN) 相关代码
│   ├── digit_recognition_model.h5
│   └── speech_recognition_model.py
├── requirements.txt    # 项目总依赖
└── README.md           # 本文档
```

## 🚀 快速开始

### 依赖环境

*   Python 3.10+
*   TensorFlow 2.13.0
*   以及 `requirements.txt` 中列出的其他库。

### 安装

1.  **克隆仓库**

    ```bash
    git clone https://github.com/hanyu-baozi/python-system.git
    cd python-system
    ```

2.  **创建虚拟环境 (推荐)**

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **安装依赖**

    ```bash
    pip install -r requirements.txt
    ```

## 💻 使用说明

### CNN (卷积神经网络)

1.  **训练模型**:

    进入 `cnn` 目录，运行训练脚本：

    ```bash
    cd cnn
    python train.py
    ```

2.  **启动 Web 应用**:

    进入 `cnn/web` 目录，运行 Flask 应用：

    ```bash
    cd cnn/web
    python app_tf.py
    ```

    然后在浏览器中打开 `http://127.0.0.1:5000`。

### CycleGAN (循环生成对抗网络)

1.  **启动 Web 应用**:

    进入 `cyclegan` 目录，运行 Flask 应用：

    ```bash
    cd cyclegan
    python app.py
    ```

    然后在浏览器中打开 `http://127.0.0.1:5000`。

### RNN (循环神经网络)

RNN 部分的代码提供了模型文件 (`digit_recognition_model.h5`) 和一个语音识别脚本 (`speech_recognition_model.py`)。你可以根据需要直接在代码中使用它们。

---

感谢使用！