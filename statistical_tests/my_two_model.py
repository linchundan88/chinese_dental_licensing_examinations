'''
Treat the exam scores as continuous values.
performance comparison of two different models on the same unit (or all units)
paired t test
'''
import numpy as np
from pathlib import Path
import pickle
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
args = parser.parse_args()
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar
from libs.my_helper_exam import parse_result


def cohens_d(group1, group2):
    """
    计算 Cohen's d 效应值（标准化均值差异）
    
    Parameters:
    group1 (array-like): 第一组数据
    group2 (array-like): 第二组数据
    
    Returns:
    float: Cohen's d 值
    """
    mean1 = np.mean(group1)
    mean2 = np.mean(group2)
    std1 = np.std(group1, ddof=1)
    std2 = np.std(group2, ddof=1)
    n1, n2 = len(group1), len(group2)
    
    # 合并标准差
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0.0
    
    return (mean1 - mean2) / pooled_std


def cohens_h(p1, p2):
    """
    计算 Cohen's h 效应值（用于比例数据）
    
    Parameters:
    p1 (float): 第一组的比例
    p2 (float): 第二组的比例
    
    Returns:
    float: Cohen's h 值
    """
    # 防止边界值问题
    p1 = max(min(p1, 0.9999), 0.0001)
    p2 = max(min(p2, 0.9999), 0.0001)
    
    # Cohen's h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))
    
    return h


def interpret_effect_size_d(d):
    """
    解释 Cohen's d 效应值的大小
    
    Parameters:
    d (float): Cohen's d 值
    
    Returns:
    str: 效应值解释
    """
    d_abs = abs(d)
    if d_abs < 0.2:
        return 'Negligible'
    elif d_abs < 0.5:
        return 'Small'
    elif d_abs < 0.8:
        return 'Medium'
    else:
        return 'Large'


def interpret_effect_size_h(h):
    """
    解释 Cohen's h 效应值的大小
    
    Parameters:
    h (float): Cohen's h 值
    
    Returns:
    str: 效应值解释
    """
    h_abs = abs(h)
    if h_abs < 0.2:
        return 'Negligible'
    elif h_abs < 0.5:
        return 'Small'
    elif h_abs < 0.8:
        return 'Medium'
    else:
        return 'Large'


if __name__ == '__main__':

    list_model_name1 = ['doubao-seed-2-0-pro-260215']
    list_model_name2 = ['gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.5']

    for model_name1 in list_model_name1:
        filename_pkl1 = f'{args.data_file}_{model_name1.replace(":", "_")}.pkl'
        with open(Path(__file__).resolve().parents[1] / 'results' /  filename_pkl1, 'rb') as f1:
            df1, list_prediction_answer1 = pickle.load(f1)
            list_correct_answers = df1['答案'].tolist()
            # list_exams = df1['试卷编号'].tolist()
            # list_units = df1['单元编号'].tolist()

        list_correct_answers1 = []
        for answer1 in list_correct_answers:
            answer1 = answer1.strip()
            answer1 = answer1[0:1]
            list_correct_answers1.append(answer1)

        for model_name2 in list_model_name2:
            if model_name1 == model_name2:
                continue

            filename_pkl2 = f'{args.data_file}_{model_name2.replace(":", "_")}.pkl'
            with open(Path(__file__).resolve().parents[1] / 'results' / filename_pkl2, 'rb') as f2:
                df2, list_prediction_answer2 = pickle.load(f2)

            list_prediction_answer1 = [parse_result(answer) for answer in list_prediction_answer1]
            list_prediction_answer2 = [parse_result(answer) for answer in list_prediction_answer2]

            # 计算每个模型在每个问题上的得分（正确为 1，错误为 0）
            scores_model1 = []
            scores_model2 = []

            for i in range(len(list_correct_answers1)):
                # 模型 1 的得分
                if list_prediction_answer1[i] == list_correct_answers1[i]:
                    scores_model1.append(1)
                else:
                    scores_model1.append(0)

                # 模型 2 的得分
                if list_prediction_answer2[i] == list_correct_answers1[i]:
                    scores_model2.append(1)
                else:
                    scores_model2.append(0)

            # 进行配对 T 检验（单边检验：检验模型 1 是否大于模型 2）
            # t_statistic, p_value_t = stats.ttest_rel(scores_model1, scores_model2, alternative='greater')
            # print(f'Paired t-test p-value: {p_value_t:.6f}')

            print(f'Model 1: {model_name1}')
            print(f'Model 2: {model_name2}')
            print(f'Sample size: {len(scores_model1)}')

            # 计算均值和标准差
            mean1 = np.mean(scores_model1)
            std1 = np.std(scores_model1, ddof=1)
            mean2 = np.mean(scores_model2)
            std2 = np.std(scores_model2, ddof=1)

            print(f'Model 1 - Accuracy: {mean1:.4f}, Std: {std1:.4f}')
            print(f'Model 2 - Accuracy: {mean2:.4f}, Std: {std2:.4f}')
            print(f'difference in mean: {mean1-mean2:.4f}')

            # 构建 McNemar 检验的列联表
            # 列联表: [[a, b], [c, d]]
            # a: 模型1正确, 模型2正确
            # b: 模型1正确, 模型2错误
            # c: 模型1错误, 模型2正确
            # d: 模型1错误, 模型2错误
            a = sum(1 for s1, s2 in zip(scores_model1, scores_model2) if s1 == 1 and s2 == 1)
            b = sum(1 for s1, s2 in zip(scores_model1, scores_model2) if s1 == 1 and s2 == 0)
            c = sum(1 for s1, s2 in zip(scores_model1, scores_model2) if s1 == 0 and s2 == 1)
            d = sum(1 for s1, s2 in zip(scores_model1, scores_model2) if s1 == 0 and s2 == 0)
            
            contingency_table = [[a, b], [c, d]]
            
            # 进行 McNemar 检验
            result_mcnemar = mcnemar(contingency_table, exact=False, correction=True)
            p_value_mcnemar = result_mcnemar.pvalue
            print(f'McNemar\'s test p-value: {p_value_mcnemar:.6f}')

            # 计算效应值 cohens_d
            # effect_size_d = cohens_d(scores_model1, scores_model2)
            # effect_interpretation_d = interpret_effect_size_d(effect_size_d)
            # print(f'Cohen\'s d (mean difference): {effect_size_d:.4f} ({effect_interpretation_d})')

            # 计算 Cohen's h（用于比例数据）
            effect_size_h = cohens_h(mean1, mean2)
            effect_interpretation_h = interpret_effect_size_h(effect_size_h)
            print(f'Cohen\'s h (proportion difference): {effect_size_h:.4f} ({effect_interpretation_h})')

            # 输出列联表
            print('\nContingency Table:')
            print('                Model 2 Correct    Model 2 Incorrect')
            print(f'Model 1 Correct        {a:6d}              {b:6d}')
            print(f'Model 1 Incorrect      {c:6d}              {d:6d}')

            print('-' * 80)
            print('\n')


    print('OK')