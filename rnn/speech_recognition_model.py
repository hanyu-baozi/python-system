import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import librosa
import sounddevice as sd
import warnings
import random
import time
from collections import Counter
import re


warnings.filterwarnings('ignore')

# ================================ 配置参数 ===================================
SAMPLE_RATE = 16000
DURATION = 3.0
MAX_PAD_LENGTH = 40
N_MFCC = 40

# 获取脚本所在目录的绝对路径
script_dir = os.path.dirname(os.path.abspath(__file__))

# 使用相对于脚本目录的相对路径
DATA_PATH = os.path.join(script_dir, 'speech_data_digits')
MODEL_PATH = os.path.join(script_dir, 'digit_recognition_model.h5')

# 固定标签顺序
LABELS = ['zero', 'one', 'two', 'three', 'four',
          'five', 'six', 'seven', 'eight', 'nine']


# ================================ 数据集管理器 ===================================
class DatasetManager:
    def __init__(self, data_path=DATA_PATH):
        self.data_path = data_path
        self.audio_files = {}
        self.audio_data = {}
        self._scan_dataset()

    def _scan_dataset(self):
        print("📂 扫描数据集中...")

        for label in LABELS:
            label_dir = os.path.join(self.data_path, label)
            if os.path.exists(label_dir):
                valid_files = []
                for filename in os.listdir(label_dir):
                    if filename.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                        full_path = os.path.join(label_dir, filename)
                        if os.path.isfile(full_path):
                            valid_files.append(full_path)
                if valid_files:
                    self.audio_files[label] = valid_files
                    print(f"  ✅ {label}: {len(valid_files)} 个文件")
                else:
                    print(f"  ⚠️ {label}: 没有找到有效音频文件")
            else:
                print(f"  ❌ {label}: 目录不存在")

    def get_audio_count(self, label):
        return len(self.audio_files.get(label, []))

    def get_total_audio_count(self):
        return sum(len(files) for files in self.audio_files.values())

    def get_random_audio(self, label):
        files = self.audio_files.get(label, [])
        return random.choice(files) if files else None

    def load_audio(self, filepath):
        if filepath in self.audio_data:
            return self.audio_data[filepath]
        try:
            audio, sr = librosa.load(filepath, sr=SAMPLE_RATE)
            if audio.size == 0 or np.all(audio == 0):
                return None
            self.audio_data[filepath] = audio
            return audio
        except Exception:
            return None


# ================================ 特征提取器 ===================================
class FeatureExtractor:
    @staticmethod
    def extract_mfcc(audio_data, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LENGTH):
        try:
            if audio_data is None or len(audio_data) == 0:
                return None
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=n_mfcc)
            mfccs = (mfccs - np.mean(mfccs)) / np.std(mfccs)
            if mfccs.shape[1] > max_pad_len:
                mfccs = mfccs[:, :max_pad_len]
            else:
                pad_width = max_pad_len - mfccs.shape[1]
                mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
            return mfccs.T
        except Exception:
            return None


# ================================ 语音识别模型 ===================================
class SpeechRecognitionModel:
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def build_cnn_lstm_model(self):
        model = Sequential([
            Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=self.input_shape),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Conv1D(filters=128, kernel_size=3, activation='relu'),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            Bidirectional(LSTM(128, return_sequences=True)),
            Dropout(0.4),
            Bidirectional(LSTM(64)),
            Dropout(0.4),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(self.num_classes, activation='softmax')
        ])
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
        self.model = model
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        if self.model is None:
            self.build_cnn_lstm_model()

        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max'),
            ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max'),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-5)
        ]

        print("🚀 开始训练模型...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        return history

    def evaluate(self, X_test, y_test):
        if self.model is None:
            print("❌ 模型未训练")
            return None

        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        y_pred = self.model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)

        report = classification_report(y_true_classes, y_pred_classes, target_names=LABELS)
        class_accuracies = {}
        for i, label in enumerate(LABELS):
            mask = y_true_classes == i
            if np.sum(mask) > 0:
                class_accuracies[label] = np.mean(y_pred_classes[mask] == i)

        return {
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'classification_report': report,
            'class_accuracies': class_accuracies,
            'confusion_matrix': confusion_matrix(y_true_classes, y_pred_classes)
        }

    def predict(self, features):
        if self.model is None:
            print("❌ 模型未加载或未训练")
            return None
        try:
            features = np.expand_dims(features, axis=0)
            predictions = self.model.predict(features, verbose=0)
            predicted_index = int(np.argmax(predictions[0]))
            predicted_label = LABELS[predicted_index]
            confidence = float(predictions[0][predicted_index])

            top_3_indices = np.argsort(predictions[0])[-3:][::-1]
            top_3 = [(LABELS[idx], float(predictions[0][idx])) for idx in top_3_indices]

            return {
                'predicted_label': predicted_label,
                'confidence': confidence,
                'top_3': top_3
            }
        except Exception as e:
            print(f"❌ 预测失败: {e}")
            return None

    def save(self, filepath=MODEL_PATH):
        if self.model:
            self.model.save(filepath)
            print(f"💾 模型已保存到: {filepath}")

    def load(self, filepath=MODEL_PATH):
        if not os.path.exists(filepath):
            print(f"❌ 模型文件不存在: {filepath}")
            return False
        try:
            self.model = load_model(filepath)
            print(f"✅ 已加载模型: {filepath}")
            return True
        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return False


# ================================ 数据准备器 ===================================
class DataPreparer:
    def __init__(self, dataset_manager, feature_extractor):
        self.dataset = dataset_manager
        self.feature_extractor = feature_extractor

    def prepare_training_data(self):
        print("⏳ 准备训练数据...")

        features = []
        labels = []
        skipped_count = 0

        for label in LABELS:
            files = self.dataset.audio_files.get(label, [])
            print(f"📁 处理 {label}: {len(files)} 个文件")
            valid_count = 0

            for filepath in files:
                audio = self.dataset.load_audio(filepath)
                if audio is None:
                    skipped_count += 1
                    continue

                feature = self.feature_extractor.extract_mfcc(audio)
                if feature is not None:
                    features.append(feature)
                    labels.append(label)
                    valid_count += 1

            print(f"  ✅ 有效样本: {valid_count} | 跳过: {len(files) - valid_count}")

        if not features:
            print("❌ 没有提取到有效特征")
            return None, None, None

        X = np.array(features)
        label_to_index = {label: idx for idx, label in enumerate(LABELS)}
        y_indices = [label_to_index[label] for label in labels]
        y = to_categorical(y_indices, num_classes=len(LABELS))

        print(f"\n✅ 数据准备完成!")
        print(f"  总样本数: {X.shape[0]}")
        print(f"  跳过无效文件: {skipped_count}")
        print(f"  特征形状: {X.shape[1:]}")

        label_counts = Counter(labels)
        print("📊 类别分布:")
        for label in LABELS:
            print(f"  {label}: {label_counts.get(label, 0)} 个样本")

        return X, y, None


# ================================ 主系统 ===================================
class DigitRecognitionSystem:
    def __init__(self):
        self.dataset = DatasetManager()
        self.feature_extractor = FeatureExtractor()
        self.data_preparer = DataPreparer(self.dataset, self.feature_extractor)
        self.model = None
        self._check_dataset()

    def _check_dataset(self):
        total_files = self.dataset.get_total_audio_count()
        if total_files == 0:
            print("❌ 没有找到音频文件!")
            print(f"💡 请确保数据集目录 '{DATA_PATH}' 存在并包含子目录 {LABELS}")
            return False
        print(f"✅ 找到 {total_files} 个音频文件")
        return True

    def ensure_model_loaded(self):
        if self.model is not None and self.model.model is not None:
            return True

        self.model = SpeechRecognitionModel((MAX_PAD_LENGTH, N_MFCC), len(LABELS))
        if self.model.load():
            return True

        print("\n❌ 未检测到训练好的模型！")
        print("自动开始训练模型...")
        self.train_model()
        if self.model and self.model.model:
            return True
        return False

    def train_model(self):
        print("\n" + "=" * 60)
        print("🏋️  训练语音识别模型")
        print("=" * 60)

        X, y, _ = self.data_preparer.prepare_training_data()
        if X is None:
            return None

        # 划分训练集、验证集和测试集
        X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)
        print(f"\n📊 数据集划分: 训练集 {X_train.shape[0]}，验证集 {X_val.shape[0]}，测试集 {X_test.shape[0]}")

        self.model = SpeechRecognitionModel(X_train.shape[1:], len(LABELS))
        history = self.model.train(X_train, y_train, X_val, y_val, epochs=100, batch_size=32)
        
        print("\n" + "=" * 60)
        print("📊 模型评估结果")
        print("=" * 60)
        
        # 评估测试集
        evaluation = self.model.evaluate(X_test, y_test)
        if evaluation:
            acc = evaluation['test_accuracy']
            print(f"🎯 测试准确率: {acc:.4f} ({acc * 100:.2f}%)")
            if acc >= 0.9:
                print("🎉 模型准确率超过 90%！")
            else:
                print("⚠️  准确率未达 90%，建议增加数据或调参")
            print(f"\n📋 分类报告:\n{evaluation['classification_report']}")
            
            # 显示每个类别的准确率
            print("\n📈 各类别准确率:")
            for label, acc in evaluation['class_accuracies'].items():
                print(f"  {label}: {acc:.4f} ({acc * 100:.2f}%)")

        self.model.save()
        return evaluation

    def test_model(self):
        if not self.ensure_model_loaded():
            return

        print("\n" + "=" * 60)
        print("🔍 模型测试")
        print("=" * 60)
        
        # 准备测试数据
        X, y, _ = self.data_preparer.prepare_training_data()
        if X is None:
            return
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # 评估模型
        evaluation = self.model.evaluate(X_test, y_test)
        if evaluation:
            acc = evaluation['test_accuracy']
            print(f"🎯 测试准确率: {acc:.4f} ({acc * 100:.2f}%)")
            print(f"\n📋 分类报告:\n{evaluation['classification_report']}")

    def run(self):
        print("\n" + "=" * 60)
        print("🎯 英文数字语音识别系统")
        print("=" * 60)
        print("💡 目标: 语音识别准确率达到90%以上")
        print("=" * 60)

        if not self._check_dataset():
            return

        # 自动训练模型
        self.train_model()
        
        print("\n" + "=" * 60)
        print("✅ 模型训练完成！")
        print(f"💾 模型已保存到: {MODEL_PATH}")
        print("=" * 60)


# ================================ 主程序 ===================================
def main():
    try:
        required_libs = ['tensorflow', 'librosa', 'sounddevice']
        for lib in required_libs:
            __import__(lib)
    except ImportError as e:
        print(f"❌ 缺少必要库: {e}")
        print("💡 请运行: pip install tensorflow librosa sounddevice")
        return

    print("\n" + "=" * 60)
    print("🔊 正在启动英文数字语音识别系统...")
    print("=" * 60)

    system = DigitRecognitionSystem()
    system.run()


if __name__ == "__main__":
    main()
