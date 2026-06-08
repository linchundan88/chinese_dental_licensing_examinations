
'''

'''
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
# include_numbering_system -1 for all, 0 exclude , 1 only
parser.add_argument('--include_numbering_system', default=-1)
parser.add_argument('--subgroup_analysis_unit', action=argparse.BooleanOptionalAction, default=False)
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
from collections import defaultdict


def plot_performance_bar_chart(model_names, accuracies, lower_bounds, upper_bounds, output_path=None):
    """
    绘制模型性能对比柱状图
    
    Parameters:
    model_names (list): 模型名称列表
    accuracies (list): 准确率列表
    lower_bounds (list): 95%置信区间下限列表
    upper_bounds (list): 95%置信区间上限列表
    output_path (Path, optional): 输出文件路径，默认为 None（仅显示）
    
    Returns:
    None
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    bar_width = 0.6
    y_pos = np.arange(len(model_names))
    
    ax.bar(y_pos, accuracies, width=bar_width, 
           yerr=[np.array(accuracies) - np.array(lower_bounds), 
                 np.array(upper_bounds) - np.array(accuracies)],
           capsize=5, color='skyblue', edgecolor='black')
    
    ax.axhline(y=0.6, color='red', linestyle='--', label='Passing score (0.6)')
    
    ax.set_ylabel('Accuracy', fontsize=14)
    ax.set_title('Question Level Model Performance Comparison', fontsize=16)
    ax.set_xticks(y_pos)
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
    ax.legend(fontsize=12)
    
    ax.set_ylim(bottom=0.0, top=1.0)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f'Bar chart saved to: {output_path}')
    
    plt.show()

if __name__ == '__main__':
    list_options = ['A', 'B', 'C', 'D', 'E']

    random.seed(800)
    np.random.seed(800)

    list_model_name = ['doubao-seed-2-0-pro-260215', 'gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.4']
    list_model_title = ['Doubao-Seed-2.0-Pro', 'Gemini-3.5-Flash', 'DeepSeek-V4-Pro', 'Qwen3.7-Max', 'GPT-5.4']
    list_model_name = ['gpt-5.5']
    list_model_title = ['GPT-5.5']
    # 用于存储绘图数据
    model_titles = []
    accuracies = []
    lower_bounds = []
    upper_bounds = []

    for idx, model_name in enumerate(list_model_name):
        print(f'model:{model_name}')
        filename_pkl = f'{args.data_file}_{model_name.replace(":", "_")}.pkl'
        print(f'Compute performance metrics of {filename_pkl }\n')
        with open(Path(__file__).resolve().parents[1] / 'results' / filename_pkl, 'rb') as f:
            df, list_prediction_answer = pickle.load(f)

        if '是否包含牙齿编号' in df.columns:
            if args.include_numbering_system == 0:
                mask = df['是否包含牙齿编号'] == 0
                list_prediction_answer = [pred for pred, m in zip(list_prediction_answer, mask) if m]
                df = df[mask].reset_index(drop=True)
            elif args.include_numbering_system == 1:
                mask = df['是否包含牙齿编号'] == 1
                list_prediction_answer = [pred for pred, m in zip(list_prediction_answer, mask) if m]
                df = df[mask].reset_index(drop=True)
            # -1: 包含所有记录，不做任何过滤

        num_records = len(df)
        list_correct_answers = df['答案'].tolist()
        list_units = df['单元编号'].tolist()

        list_predictions = []
        number_parsing_errors = 0
        number_correct, number_errors = 0, 0
        unit_predictions = defaultdict(list)

        for i, (correct_answer, prediction_answer, unit_id) in enumerate(zip(list_correct_answers, list_prediction_answer, list_units)):
            correct_answer = correct_answer.strip()
            correct_answer = correct_answer[0:1]
            prediction_answer = parse_result(prediction_answer)

            if prediction_answer in list_options:
                if correct_answer.strip() == prediction_answer.strip():
                    number_correct += 1
                    list_predictions.append(1)
                    unit_predictions[unit_id].append(1)
                else:
                    number_errors += 1
                    list_predictions.append(0)
                    unit_predictions[unit_id].append(0)
            else:
                print('parsing error:', prediction_answer)
                number_parsing_errors += 1
                list_predictions.append(0)
                unit_predictions[unit_id].append(0)

        if number_parsing_errors > 0:
            print(f'number of parsing errors: {number_parsing_errors}, percent of parsing errors: {number_parsing_errors / num_records:.3%}')
        # print(f'number of correct answers: {number_correct}, percent of correct answers: {round(number_correct / num_records,3)}')
        # print(f'number of error answers: {number_errors}, percent of error answers: {round(number_errors / num_records,3)}')

        correct_rate = np.mean(list_predictions)
        print(f'correct_rate:{round(correct_rate,3)}')
        lower_correct_rate_95, higher_correct_rate_95 = my_bootstrap(list_predictions, np.mean, sampling_times=1000, c=0.95)
        print(f'(lower_correct_rate_95:{round(lower_correct_rate_95,3)}~higher_correct_rate_95:{round(higher_correct_rate_95,3)})')
        
        # 收集绘图数据
        model_titles.append(list_model_title[idx])
        accuracies.append(correct_rate)
        lower_bounds.append(lower_correct_rate_95)
        upper_bounds.append(higher_correct_rate_95)
        
        # lower_correct_rate_99, higher_correct_rate_99 = my_bootstrap(list_predictions, np.mean, sampling_times=1000, c=0.99)
        # print(f'(lower_correct_rate_99:{round(lower_correct_rate_99,3)}~higher_correct_rate_99:{round(higher_correct_rate_99,3)})')

        print('\n' + '='*60)
        print('Performance metrics by unit:')

        # subgroup analysis for units
        if args.subgroup_analysis_unit:
            sorted_units = sorted(unit_predictions.keys())
            unit_correct_rates = []  # 用于存储每个单元的准确率

            for unit_id in sorted_units:
                unit_preds = unit_predictions[unit_id]
                unit_num = len(unit_preds)
                unit_correct = sum(unit_preds)
                unit_correct_rate = np.mean(unit_preds)
                unit_correct_rates.append(unit_correct_rate)  # 收集准确率

                assert unit_num>0, f'{unit_num} questions in unit {unit_id}'

                lower_95, higher_95 = my_bootstrap(unit_preds, np.mean, c=0.95)
                # lower_99, higher_99 = my_bootstrap(unit_preds, np.mean, c=0.99)

                print(f'\nUnit {unit_id}:')
                print(f'  Total questions: {unit_num}')
                print(f'  Correct answers: {unit_correct}')
                print(f'  Correct rate: {round(unit_correct_rate,3)}')
                print(f'  95% CI: ({round(lower_95,3)} ~ {round(higher_95,3)})')
                # print(f'  99% CI: ({round(lower_99,3)} ~ {round(higher_99,3)})')

            # 计算所有单元的准确率均值和方差
            assert len(unit_correct_rates) > 0, f'{model_name} has no unit correct answers'
            mean_accuracy = np.mean(unit_correct_rates)
            std_accuracy = np.std(unit_correct_rates, ddof=0)  # 总体标准差
            var_accuracy = np.var(unit_correct_rates, ddof=0)  # 总体方差

            print(f'Model: {model_name}')
            print(f'Total units: {len(unit_correct_rates)}')
            print(f'Mean accuracy across all units: {round(mean_accuracy, 4)}')
            print(f'Variance of accuracy: {round(var_accuracy, 4)}')
            print(f'Std dev of accuracy: {round(std_accuracy, 4)}')

            print('\n' + '=' * 60)

    
    # 绘制柱状图
    print('\n' + '='*60)
    print('Generating bar chart...')
    
    output_path = Path(__file__).resolve().parents[1] / 'results' / 'model_performance_question_level.png'
    plot_performance_bar_chart(model_titles, accuracies, lower_bounds, upper_bounds, output_path)

    print('OK')
