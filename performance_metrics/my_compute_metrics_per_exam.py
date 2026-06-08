'''

'''
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
# include_numbering_system -1 for all, 0 exclude , 1 only
parser.add_argument('--include_numbering_system', default=-1)
args = parser.parse_args()
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import random
import matplotlib.pyplot as plt
from libs.my_helper_exam import parse_result
from libs.my_helper_ststistics import my_bootstrap
import pickle
from collections import defaultdict


def plot_grouped_bar_chart(exam_ids, model_titles, model_exam_accuracies, output_path=None):
    """
    绘制分组柱状图，展示每个模型在每个考试上的准确率
    
    Parameters:
    exam_ids (list): 考试ID列表（已排序）
    model_titles (list): 模型标题列表
    model_exam_accuracies (dict): {model_name: {exam_id: accuracy}}
    output_path (Path, optional): 输出文件路径，默认为 None（仅显示）
    
    Returns:
    None
    """
    num_exams = len(exam_ids)
    num_models = len(model_titles)
    bar_width = 0.15
    x_pos = np.arange(num_exams)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    model_names = list(model_exam_accuracies.keys())
    for idx, model_title in enumerate(model_titles):
        model_name = model_names[idx]
        accuracies = [model_exam_accuracies[model_name].get(exam_id, 0) for exam_id in exam_ids]
        ax.bar(x_pos + idx * bar_width, accuracies, width=bar_width, label=model_title)
    
    ax.axhline(y=60, color='red', linestyle='--', label='Passing score (60)')
    
    ax.set_ylabel('Score', fontsize=16)
    ax.set_title('Exam Level Model Performance Comparison', fontsize=18)
    ax.set_xticks(x_pos + bar_width * (num_models - 1) / 2)
    ax.set_xticklabels([f'Exam {e}' for e in exam_ids], fontsize=14)
    ax.legend(fontsize=14)
    
    ax.set_ylim(bottom=0.0, top=100.0)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f'Grouped bar chart saved to: {output_path}')
    
    plt.show()


if __name__ == '__main__':
    list_options = ['A', 'B', 'C', 'D', 'E']

    random.seed(800)
    np.random.seed(800)

    list_model_name = ['doubao-seed-2-0-pro-260215', 'gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.5']
    list_model_title = ['Doubao-Seed-2.0-Pro', 'Gemini-3.5-Flash', 'DeepSeek-V4-Pro', 'Qwen3.7-Max', 'GPT-5.5']

    list_model_name = ['qwen3.7-max', 'gpt-5.5']
    list_model_title = ['GPT-5.5']

    # 用于存储绘图数据
    all_exam_ids = set()
    model_exam_accuracies = {}  # {model_name: {exam_id: accuracy}}

    for idx, model_name in enumerate(list_model_name):        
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
        list_exams = df['试卷编号'].tolist()

        exam_predictions = defaultdict(list)
        number_correct,  number_errors = 0, 0
        for i, (correct_answer, prediction_answer, exam_id) in enumerate(zip(list_correct_answers, list_prediction_answer, list_exams)):
            correct_answer = correct_answer.strip()
            correct_answer = correct_answer[0:1]
            prediction_answer = parse_result(prediction_answer)

            if prediction_answer in list_options:
                if correct_answer.strip() == prediction_answer.strip():
                    number_correct += 1
                    exam_predictions[exam_id].append(1)
                else:
                    number_errors += 1
                    exam_predictions[exam_id].append(0)
            else:
                print('parsing error:', prediction_answer)
                number_errors += 1
                exam_predictions[exam_id].append(0)

        # 存储当前模型的考试准确率
        model_exam_accuracies[model_name] = {}
        
        # subgroup analysis for exams
        sorted_exams = sorted(exam_predictions.keys())
        exam_correct_rates = []  # 用于存储每个考试的准确率

        for exam_id in sorted_exams:
            exam_preds = exam_predictions[exam_id]
            unit_num = len(exam_preds)
            unit_correct = sum(exam_preds)
            unit_correct_rate = np.mean(exam_preds)
            unit_score = unit_correct_rate * 100
            exam_correct_rates.append(unit_correct_rate)  # 收集准确率
            model_exam_accuracies[model_name][exam_id] = unit_score  # 存储分数到字典

            all_exam_ids.add(exam_id)  # 收集所有考试ID

            assert unit_num>0, f'{unit_num} questions in unit {exam_id}'

            print(f'\nExam {exam_id}:')
            # print(f'  Total questions: {unit_num}')
            # print(f'  Correct answers: {unit_correct}')
            print(f'  Score: {round(unit_score, 3)}')

            lower_95, higher_95 = my_bootstrap(exam_preds, np.mean, sampling_times=1000, c=0.95)
            print(f'  95% CI: ({round(lower_95 * 100, 3)} ~ {round(higher_95 * 100, 3)})')

            # lower_99, higher_99 = my_bootstrap(exam_preds, np.mean, sampling_times=1000, c=0.99)
            # print(f'  99% CI: ({round(lower_99,3)} ~ {round(higher_99,3)})')

        assert len(exam_correct_rates) > 0, f'{model_name} has no exam correct answers'

        mean_accuracy = np.mean(exam_correct_rates)
        std_accuracy = np.std(exam_correct_rates, ddof=0)  # 总体标准差

        print('\n')
        print(f'Mean score across all exams: {round(mean_accuracy * 100, 3)}')
        print(f'Std dev of score: {round(std_accuracy * 100, 3)}')
        print('\n' + '=' * 60)


    # 绘制分组柱状图
    print('\n' + '='*60)
    print('Generating grouped bar chart...')
    
    sorted_exam_ids = sorted(all_exam_ids)
    output_path = Path(__file__).resolve().parents[1] / 'results' / 'model_performance_exam_level.png'
    plot_grouped_bar_chart(sorted_exam_ids, list_model_title, model_exam_accuracies, output_path)

    print('OK')