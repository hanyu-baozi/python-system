# CNN项目启动脚本
echo "启动CNN项目..."
cd /d "c:\Users\admin\Desktop\python-system\cnn"
echo "当前目录: %cd%"
echo "可用命令:"
echo - python train.py          # 训练模型
echo - python eval.py           # 评估模型
echo - python inference.py      # 推理
echo - python web/app_tf.py     # 启动Web服务