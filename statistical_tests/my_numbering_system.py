import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
# # gemini-3.5-flash deepseek-v4-pro qwen3.7-max gpt-5.4
args = parser.parse_args()
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import numpy as np
import random
from scipy import stats
from scipy.stats import ttest_ind, levene, shapiro, chi2_contingency, fisher_exact
import pickle
import warnings
from libs.my_helper_exam import parse_result
warnings.filterwarnings('ignore')


def proportions_ztest(count, nobs):
    """
    双比例z检验（手动实现，兼容旧版本scipy）
    
    Parameters:
    count (array-like): 两组的成功数
    nobs (array-like): 两组的样本量
    
    Returns:
    tuple: (z_statistic, p_value)
    """
    count = np.asarray(count)
    nobs = np.asarray(nobs)
    
    # 计算比例
    p1 = count[0] / nobs[0]
    p2 = count[1] / nobs[1]
    
    # 计算合并比例
    pooled_p = np.sum(count) / np.sum(nobs)
    
    # 计算标准误
    se = np.sqrt(pooled_p * (1 - pooled_p) * (1/nobs[0] + 1/nobs[1]))
    
    if se == 0:
        return 0.0, 1.0
    
    # 计算z值
    z_stat = (p1 - p2) / se
    
    # 计算双尾p值
    p_value = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))
    
    return z_stat, p_value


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


def interpret_effect_size(d):
    """
    解释效应值的大小
    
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


def perform_t_test(group1, group2, group_name1, group_name2):
    """Perform independent samples t-test and check assumptions"""
    print(f"\n{'='*60}")
    print(f"Independent Samples t-test: {group_name1} vs {group_name2}")
    print(f"Sample size - {group_name1}: {len(group1)}, {group_name2}: {len(group2)}")
    print(f"Mean (accuracy) - {group_name1}: {group1.mean():.4f}, {group_name2}: {group2.mean():.4f}")
    
    # Normality test (Shapiro-Wilk test)
    stat1, p1 = shapiro(group1)
    stat2, p2 = shapiro(group2)
    print(f"\nNormality Test (Shapiro-Wilk):")
    print(f"  {group_name1}: W={stat1:.4f}, p={p1:.4f} {'✓ Normally distributed' if p1 > 0.05 else '✗ Not normally distributed'}")
    print(f"  {group_name2}: W={stat2:.4f}, p={p2:.4f} {'✓ Normally distributed' if p2 > 0.05 else '✗ Not normally distributed'}")
    
    # Homogeneity of variance test (Levene test)
    stat_levene, p_levene = levene(group1, group2)
    print(f"\nHomogeneity of Variance Test (Levene):")
    print(f"  F={stat_levene:.4f}, p={p_levene:.4f} {'✓ Equal variance' if p_levene > 0.05 else '✗ Unequal variance'}")
    
    # Independent samples t-test
    equal_var = p_levene > 0.05
    t_stat, p_value = ttest_ind(group1, group2, equal_var=equal_var)
    
    print(f"\nIndependent Samples t-test Results:")
    print(f"  t-value={t_stat:.4f}, p-value={p_value:.6f}")
    print(f"  {'✓ Significant difference (p<0.05)' if p_value < 0.05 else '✗ No significant difference (p≥0.05)'}")
    print(f"  Assumption: {'Equal variance' if equal_var else 'Unequal variance (Welch test)'}")
    
    return p_value


def perform_chi_square_test(group1_correct, group1_total, group2_correct, group2_total, group_name1, group_name2):
    """Perform Chi-square test (more suitable for binary data)"""
    print(f"\n{'='*60}")
    print("Chi-square Test (Suitable for Binary Categorical Data)")
    
    table = [
        [group1_correct, group1_total - group1_correct],
        [group2_correct, group2_total - group2_correct]
    ]
    
    chi2, p_value, dof, expected = chi2_contingency(table)
    print(f"Contingency Table:")
    print(f"        Correct    Incorrect")
    print(f"{group_name1}    {table[0][0]:6d}   {table[0][1]:6d}")
    print(f"{group_name2}    {table[1][0]:6d}   {table[1][1]:6d}")
    print(f"\nChi-square Test Results:")
    print(f"  χ²={chi2:.4f}, df={dof}, p-value={p_value:.6f}")
    print(f"  {'✓ Significant difference (p<0.05)' if p_value < 0.05 else '✗ No significant difference (p≥0.05)'}")
    
    return p_value


def perform_fishers_exact_test(group1_correct, group1_total, group2_correct, group2_total, group_name1, group_name2):
    """Perform Fisher's exact test (suitable for small sample sizes)"""
    print(f"\n{'='*60}")
    print("Fisher's Exact Test (Suitable for Small Sample Sizes)")
    
    table = [
        [group1_correct, group1_total - group1_correct],
        [group2_correct, group2_total - group2_correct]
    ]
    
    odds_ratio, p_value = fisher_exact(table)
    print(f"Contingency Table:")
    print(f"        Correct    Incorrect")
    print(f"{group_name1}    {table[0][0]:6d}   {table[0][1]:6d}")
    print(f"{group_name2}    {table[1][0]:6d}   {table[1][1]:6d}")
    print(f"\nFisher's Exact Test Results:")
    print(f"  Odds Ratio: {odds_ratio:.4f}")
    print(f"  p-value={p_value:.6f}")
    print(f"  {'✓ Significant difference (p<0.05)' if p_value < 0.05 else '✗ No significant difference (p≥0.05)'}")
    
    return p_value, odds_ratio


def perform_two_proportion_z_test(group1_correct, group1_total, group2_correct, group2_total, group_name1, group_name2):
    """Perform two-proportion z-test"""
    print(f"\n{'='*60}")
    print("Two-Proportion Z-Test")
    
    # Calculate proportions
    p1 = group1_correct / group1_total
    p2 = group2_correct / group2_total
    pooled_p = (group1_correct + group2_correct) / (group1_total + group2_total)
    
    print(f"Proportion - {group_name1}: {p1:.4f} ({group1_correct}/{group1_total})")
    print(f"Proportion - {group_name2}: {p2:.4f} ({group2_correct}/{group2_total})")
    print(f"Difference: {p1 - p2:.4f}")
    print(f"Pooled proportion: {pooled_p:.4f}")
    
    # Perform two-proportion z-test
    count = np.array([group1_correct, group2_correct])
    nobs = np.array([group1_total, group2_total])
    z_stat, p_value = proportions_ztest(count, nobs)
    
    print(f"\nTwo-Proportion Z-Test Results:")
    print(f"  z-value={z_stat:.4f}, p-value={p_value:.6f}")
    print(f"  {'✓ Significant difference (p<0.05)' if p_value < 0.05 else '✗ No significant difference (p≥0.05)'}")
    
    return p_value


if __name__ == '__main__':
    random.seed(800)
    np.random.seed(800)

    list_model_name = ['doubao-seed-2-0-pro-260215', 'gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.5']

    for model_name in list_model_name:
        print(f'model name: {model_name}')
        filename_pkl = f'{args.data_file}_{model_name.replace(":", "_")}.pkl'
        print(f'Statistical analysis data file: {filename_pkl}')

        with open(Path(__file__).resolve().parents[1] / 'results' / filename_pkl, 'rb') as f:
            df, list_prediction_answer = pickle.load(f)

        # Calculate correctness for each record using parse_result (consistent with my_compute_metrics_per_question_with_without.py)
        list_options = ['A', 'B', 'C', 'D', 'E']
        df['correct'] = 0
        for idx, (correct_answer, prediction_answer) in enumerate(zip(df['答案'], list_prediction_answer)):
            correct_answer = correct_answer.strip()[0:1]
            parsed_prediction = parse_result(prediction_answer)
            if parsed_prediction in list_options and correct_answer == parsed_prediction:
                df.loc[idx, 'correct'] = 1

        field_name = '是否包含牙齿编号'

        print(f"\nData summary:")
        print(f"  Total sample size: {len(df)}")
        print(f"  {field_name}=0 sample size: {sum(df[field_name] == 0)}")
        print(f"  {field_name}=1 sample size: {sum(df[field_name] == 1)}")
        print(f"  Overall accuracy rate: {df['correct'].mean():.4f}")
        print(f"  Accuracy rate of {field_name}=0: {df[df[field_name] == 0]['correct'].mean():.4f}")
        print(f"  Accuracy rate of {field_name}=1: {df[df[field_name] == 1]['correct'].mean():.4f}")

        # Extract two groups
        group0 = df[df[field_name] == 0]['correct'].values
        group1 = df[df[field_name] == 1]['correct'].values
        group_name0 = "Questions without tooth notation"
        group_name1 = "Questions with tooth notation"

        # Calculate Cohen's h (for proportion data)
        p0 = group0.mean()
        p1 = group1.mean()
        effect_size_h = cohens_h(p0, p1)
        effect_interpretation_h = interpret_effect_size_h(effect_size_h)
        print(f"\n  Cohen's h: {effect_size_h:.4f}")
        print(f"  Interpretation: {effect_interpretation_h}")
        print(f"Cohen's h effect size: {effect_size_h:.4f} ({effect_interpretation_h})")

        # Perform independent samples t-test
        # print("\n" + "="*80)
        # print("Analysis: Independent Samples t-test")
        # print("Groups: " + group_name0 + " vs " + group_name1)
        # print("="*80)

        # t_p_value = perform_t_test(group0, group1, group_name0, group_name1)
        # print(f"\nIndependent t-test p-value: {t_p_value:.6f}")

        # Perform Chi-square test (as supplementary analysis)
        # chi2_p_value = perform_chi_square_test(
        #     sum(group0), len(group0),
        #     sum(group1), len(group1),
        #     group_name0, group_name1
        # )
        # print(f"Chi-square test p-value: {chi2_p_value:.6f}")

        # Perform Fisher's exact test
        fisher_p_value, odds_ratio = perform_fishers_exact_test(
            sum(group0), len(group0),
            sum(group1), len(group1),
            group_name0, group_name1
        )
        print(f"Fisher's exact test p-value: {fisher_p_value:.6f}")
        print(f"Fisher's exact test Odds Ratio: {odds_ratio:.4f}")

        # Perform two-proportion z-test
        # z_p_value = perform_two_proportion_z_test(
        #     sum(group0), len(group0),
        #     sum(group1), len(group1),
        #     group_name0, group_name1
        # )
        # print(f"Two-proportion z-test p-value: {z_p_value:.6f}")


        # print(f"Cohen's d effect size: {effect_size:.4f} ({interpret_effect_size(effect_size)})")


        print("="*80)

    print('OK.')