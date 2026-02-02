import tensorflow.compat.v1 as tf
import os
import numpy as np

# 设置TensorFlow 1.x模式，禁用TensorFlow 2.x的行为
tf.disable_v2_behavior()

def analyze_validation_performance(eval_dir):
    """分析验证集性能"""
    print("正在分析验证集评估结果...")
    
    # 获取所有事件文件（TensorFlow事件文件以events.out.tfevents开头）
    event_files = []
    for root, dirs, files in os.walk(eval_dir):
        for file in files:
            if file.startswith('events.out.tfevents'):
                event_files.append(os.path.join(root, file))
    
    # 按时间戳排序（文件名中的数字部分是时间戳）
    event_files.sort(key=lambda x: int(x.split('.')[-2]))
    
    # 存储评估结果
    eval_results = []
    
    # 解析每个事件文件
    for event_file in event_files:
        try:
            # 使用summary_iterator读取事件文件
            for event in tf.train.summary_iterator(event_file):
                # 只处理带有global_step的事件（跳过步骤为0的事件）
                if event.step > 0:
                    step_result = {
                        'global_step': event.step,
                        'file': os.path.basename(event_file),
                        'metrics': {}
                    }
                    
                    # 提取所有评估指标（summary中的value）
                    for value in event.summary.value:
                        step_result['metrics'][value.tag] = value.simple_value
                    
                    # 只添加有指标的结果
                    if step_result['metrics']:
                        eval_results.append(step_result)
        except Exception as e:
            print(f"解析文件 {os.path.basename(event_file)} 时出错: {e}")
    
    return eval_results

# 执行分析
eval_dir = './logs/train/eval'
eval_results = analyze_validation_performance(eval_dir)

# 打印分析结果
print("\n" + "="*60)
print("验证集性能分析结果")
print("="*60)

if not eval_results:
    print("未找到验证集评估结果")
else:
    # 按步骤排序
    eval_results.sort(key=lambda x: x['global_step'])
    
    print("\n1. 评估步骤列表：")
    print("-"*40)
    for result in eval_results:
        print(f"   步骤: {result['global_step']}，文件: {result['file']}")
    
    # 获取所有可用指标
    all_metrics = set()
    for result in eval_results:
        all_metrics.update(result['metrics'].keys())
    
    print(f"\n2. 可用评估指标：")
    print("-"*40)
    for metric in sorted(all_metrics):
        print(f"   - {metric}")
    
    # 分析主要指标趋势
    print("\n3. 主要指标趋势分析：")
    print("-"*40)
    
    # 常见的关键指标
    key_metrics = ['loss', 'accuracy']
    
    for metric in key_metrics:
        # 查找包含该指标的所有tag
        relevant_tags = [tag for tag in all_metrics if metric in tag.lower()]
        
        for tag in relevant_tags:
            print(f"\n   指标: {tag}")
            values = []
            steps = []
            
            for result in eval_results:
                if tag in result['metrics']:
                    steps.append(result['global_step'])
                    values.append(result['metrics'][tag])
            
            if steps:
                # 计算基本统计信息
                min_val = np.min(values)
                max_val = np.max(values)
                avg_val = np.mean(values)
                last_val = values[-1]
                
                print(f"      步骤范围: {steps[0]} - {steps[-1]}")
                print(f"      最小值: {min_val:.6f}")
                print(f"      最大值: {max_val:.6f}")
                print(f"      平均值: {avg_val:.6f}")
                print(f"      最终值: {last_val:.6f}")
                
                # 判断趋势（根据指标类型判断上升或下降是改善）
                if len(values) > 1:
                    # 对于准确率，上升是改善；对于损失，下降是改善
                    if 'accuracy' in tag.lower():
                        if values[-1] > values[0]:
                            print(f"      趋势: 上升 (改善)")
                        elif values[-1] < values[0]:
                            print(f"      趋势: 下降 (恶化)")
                        else:
                            print(f"      趋势: 稳定")
                    else:
                        # 对于损失等指标
                        if values[-1] < values[0]:
                            print(f"      趋势: 下降 (改善)")
                        elif values[-1] > values[0]:
                            print(f"      趋势: 上升 (恶化)")
                        else:
                            print(f"      趋势: 稳定")
    
    # 保存结果到文件以便查看
    output_file = './validation_performance.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("验证集性能分析结果\n")
        f.write("="*60 + "\n\n")
        
        for result in eval_results:
            f.write(f"步骤: {result['global_step']}\n")
            for tag, value in result['metrics'].items():
                f.write(f"  {tag}: {value}\n")
            f.write("\n")
    
    print(f"\n4. 完整结果已保存到: {output_file}")
    
    # 总结
    print("\n5. 性能总结：")
    print("-"*40)
    last_result = eval_results[-1]
    print(f"   最终评估步骤: {last_result['global_step']}")
    
    # 找出最佳性能（基于loss或accuracy）
    best_loss = float('inf')
    best_accuracy = 0.0
    best_step = 0
    
    for result in eval_results:
        # 检查loss
        loss_tags = [tag for tag in result['metrics'] if 'loss' in tag.lower()]
        if loss_tags:
            loss = result['metrics'][loss_tags[0]]
            if loss < best_loss:
                best_loss = loss
                best_step = result['global_step']
        
        # 检查accuracy
        acc_tags = [tag for tag in result['metrics'] if 'accuracy' in tag.lower()]
        if acc_tags:
            acc = result['metrics'][acc_tags[0]]
            if acc > best_accuracy:
                best_accuracy = acc
    
    print(f"   最佳损失值: {best_loss:.6f} (在步骤 {best_step})")
    print(f"   最高准确率: {best_accuracy:.6f}")
    
    # 模型表现判断
    print("\n6. 模型表现评估：")
    print("-"*40)
    if best_accuracy > 0.9:
        print("   模型表现优秀：准确率超过90%")
    elif best_accuracy > 0.8:
        print("   模型表现良好：准确率在80%-90%之间")
    elif best_accuracy > 0.7:
        print("   模型表现一般：准确率在70%-80%之间")
    else:
        print("   模型表现较差：准确率低于70%")

# 执行函数
analyze_validation_performance(eval_dir)