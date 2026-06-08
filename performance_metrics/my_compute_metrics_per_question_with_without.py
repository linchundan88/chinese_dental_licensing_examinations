'''
compute performance  metrics per question with and without tooth numbering
'''
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
args = parser.parse_args()
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import matplotlib.pyplot as plt
from libs.my_helper_exam import parse_result
from libs.my_helper_ststistics import my_bootstrap
import pickle
import random


def plot_performance_bar_chart(model_names, accuracies_with, accuracies_without, 
                               lower_bounds_with, upper_bounds_with,
                               lower_bounds_without, upper_bounds_without,
                               output_path=None):
    """
    绘制模型性能对比柱状图（区分是否包含牙齿编号）
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(model_names))
    bar_width = 0.35
    
    # 不包含牙齿编号（放在前面）
    bars1 = ax.bar(x - bar_width/2, accuracies_without, bar_width, 
                   yerr=[np.array(accuracies_without) - np.array(lower_bounds_without), 
                         np.array(upper_bounds_without) - np.array(accuracies_without)],
                   capsize=5, color='salmon', edgecolor='black', label='Without tooth numbering notation')
    
    # 包含牙齿编号（放在后面）
    bars2 = ax.bar(x + bar_width/2, accuracies_with, bar_width, 
                   yerr=[np.array(accuracies_with) - np.array(lower_bounds_with), 
                         np.array(upper_bounds_with) - np.array(accuracies_with)],
                   capsize=5, color='skyblue', edgecolor='black', label='With tooth numbering notation')
    
    ax.set_ylabel('Accuracy', fontsize=14)
    ax.set_title('Model Performance: With vs Without Tooth Numbering Notation', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
    ax.legend(fontsize=12)
    
    ax.set_ylim(bottom=0.0, top=1.0)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f'Bar chart saved to: {output_path}')
    
    plt.show()


if __name__ == '__main__':
    random.seed(800)
    np.random.seed(800)

    list_model_name = ['doubao-seed-2-0-pro-260215', 'gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.5']
    list_model_title = ['Doubao-Seed-2.0-Pro', 'Gemini-3.5-Flash', 'DeepSeek-V4-Pro', 'Qwen3.7-Max', 'GPT-5.5']

    list_options = ['A', 'B', 'C', 'D', 'E']

    # 用于存储绘图数据
    model_titles = []
    accuracies_with = []
    accuracies_without = []
    lower_bounds_with = []
    upper_bounds_with = []
    lower_bounds_without = []
    upper_bounds_without = []

    for idx, model_name in enumerate(list_model_name):
        print(f'\n{"="*60}')
        print(f'model: {model_name}')
        print(f'{"="*60}')
        
        filename_pkl = f'{args.data_file}_{model_name.replace(":", "_")}.pkl'
        print(f'Compute performance metrics of {filename_pkl}\n')
        
        with open(Path(__file__).resolve().parents[1] / 'results' / filename_pkl, 'rb') as f:
            df, list_prediction_answer = pickle.load(f)

        list_correct_answers = df['答案'].tolist()

        # 分别处理包含和不包含牙齿编号的题目（先处理without，再处理with）
        for notation_flag, notation_label in [(0, 'Without tooth numbering notation'), (1, 'With tooth numbering notation')]:
            print(f'\n--- {notation_label} ---')
            
            mask = df['是否包含牙齿编号'] == notation_flag
            df_subset = df[mask].reset_index(drop=True)
            list_prediction_subset = [pred for pred, m in zip(list_prediction_answer, mask) if m]
            list_correct_subset = [ans for ans, m in zip(list_correct_answers, mask) if m]
            
            num_records = len(df_subset)
            print(f'  Total questions: {num_records}')
            
            if num_records == 0:
                print(f'  No questions in this category, skipping.')
                if notation_flag == 1:
                    accuracies_with.append(0)
                    lower_bounds_with.append(0)
                    upper_bounds_with.append(0)
                else:
                    accuracies_without.append(0)
                    lower_bounds_without.append(0)
                    upper_bounds_without.append(0)
                continue

            list_predictions = []
            number_parsing_errors = 0
            number_correct = 0

            for correct_answer, prediction_answer in zip(list_correct_subset, list_prediction_subset):
                correct_answer = correct_answer.strip()[0:1]
                prediction_answer = parse_result(prediction_answer)

                if prediction_answer in list_options:
                    if correct_answer == prediction_answer:
                        number_correct += 1
                        list_predictions.append(1)
                    else:
                        list_predictions.append(0)
                else:
                    print(f'  parsing error: {prediction_answer}')
                    number_parsing_errors += 1
                    list_predictions.append(0)

            if number_parsing_errors > 0:
                print(f'  Number of parsing errors: {number_parsing_errors} ({number_parsing_errors / num_records:.3%})')

            correct_rate = np.mean(list_predictions)
            print(f'  Accuracy: {correct_rate:.3f}')
            
            lower_95, higher_95 = my_bootstrap(list_predictions, np.mean, sampling_times=1000, c=0.95)
            print(f'  95% CI: ({lower_95:.3f} ~ {higher_95:.3f})')
            
            # 收集绘图数据
            if notation_flag == 1:
                accuracies_with.append(correct_rate)
                lower_bounds_with.append(lower_95)
                upper_bounds_with.append(higher_95)
            else:
                accuracies_without.append(correct_rate)
                lower_bounds_without.append(lower_95)
                upper_bounds_without.append(higher_95)

        # 收集模型标题
        model_titles.append(list_model_title[idx])
        
        # 计算 With vs Without 的准确率差异
        acc_with = accuracies_with[-1] if accuracies_with else 0
        acc_without = accuracies_without[-1] if accuracies_without else 0
        diff = round(acc_with - acc_without, 3)
        print(f'\n  >>> Accuracy Difference (With - Without): {diff:+.3f}')

    # 绘制柱状图
    print('\n' + '='*60)
    print('Generating bar chart...')
    
    output_path = Path(__file__).resolve().parents[1] / 'results' / 'model_performance_with_without_numbering_notation.png'
    plot_performance_bar_chart(
        model_titles, 
        accuracies_with, accuracies_without,
        lower_bounds_with, upper_bounds_with,
        lower_bounds_without, upper_bounds_without,
        output_path
    )

    print('OK')
