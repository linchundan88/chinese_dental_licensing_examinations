'''
修复预测出错的记录
重新执行包含错误信息的记录（如 "System Error: empty str", "System Error: Request timed out", "502 Bad Gateway"）
并将结果保存到原来的pkl文件
'''

import pandas as pd
from dotenv import load_dotenv
import pickle
import argparse
import time
from pathlib import Path
from libs.my_helper_exam import list_instructions, concat_input_text, instruction_Palmer, instruction_FDI
from libs.my_helper_llm import process_llm_prediction

parser = argparse.ArgumentParser()
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
parser.add_argument('--numbering_notation', default='FDI')  # FDI, Palmer or ''
parser.add_argument('--instruction_no', type=int, default=0)
parser.add_argument('--input_text_prefix', default='')
parser.add_argument('--input_text_suffix', default='')
parser.add_argument('--timeout', type=int, default=120)
parser.add_argument('--temperature', type=int, default=-1)
parser.add_argument('--max_completion_tokens', type=int, default=-1)
args = parser.parse_args()
load_dotenv()
from libs.my_helper_llm import get_llm_client


def is_error_answer(answer):
    """检查答案是否为错误信息"""
    error_keywords = [
        'System Error: empty str',
        'System Error: Request timed out',
        'Error: completion.choices is None',
        '502 Bad Gateway',
        'System Error',
        'Request timed out',
        'Bad Gateway'
    ]
    return any(keyword in str(answer) for keyword in error_keywords)


if __name__ == '__main__':
    print('data file:', args.data_file)
    
    # list_model_name = ['doubao-seed-2-0-pro-260215', 'gemini-3.5-flash', 'deepseek-v4-pro', 'qwen3.7-max', 'gpt-5.4']
    list_model_name = ['gpt-5.5']
    # 读取Excel数据
    df = pd.read_excel(Path(__file__).resolve().parent / 'datafiles' / f'{args.data_file}.xlsx')
    
    path_save_results = Path(__file__).resolve().parent / 'results'
    path_save_results.mkdir(exist_ok=True, parents=True)
    
    for model_name in list_model_name:
        print('\n' + '='*50)
        print(f'处理模型: {model_name}')
        print('='*50)
        
        # 读取原有pkl文件
        file_pkl = path_save_results / f'{args.data_file}_{model_name.replace(":", "_")}.pkl'
        
        if not file_pkl.exists():
            print(f"跳过：pkl文件不存在: {file_pkl}")
            continue
        
        with open(file_pkl, 'rb') as f:
            df_saved, list_prediction_answer = pickle.load(f)
        
        print(f"读取pkl文件: {file_pkl}")
        print(f"总记录数: {len(list_prediction_answer)}")
        
        # 找出错误的记录
        error_indices = []
        for idx, answer in enumerate(list_prediction_answer):
            if is_error_answer(answer):
                error_indices.append(idx)
                print(f"  错误记录 [{idx}]: {answer[:80]}")
        
        print(f"\n发现 {len(error_indices)} 条错误记录")
        
        if len(error_indices) == 0:
            print("没有发现错误记录，跳过。")
            continue
        
        # 初始化LLM客户端
        llm_client = get_llm_client(model_name, timeout=args.timeout)
        
        # 重新预测错误记录（单线程）
        print(f"\n开始重新预测 {len(error_indices)} 条错误记录...")
        start_time = time.time()
        
        for idx in error_indices:
            record = df.loc[idx]
            system_prompt = list_instructions[args.instruction_no]
            if '是否包含牙齿编号' in record and record['是否包含牙齿编号'] == 1:
                if args.numbering_notation == 'FDI':
                    system_prompt += instruction_FDI
                elif args.numbering_notation == 'Palmer':
                    system_prompt += instruction_Palmer
            
            user_prompt = concat_input_text(record, args.input_text_prefix, args.input_text_suffix)
            answer = process_llm_prediction(llm_client, model_name, system_prompt, user_prompt,
                                            args.temperature, args.max_completion_tokens)
            print(f'重新预测 [{idx}]: {answer}')
            list_prediction_answer[idx] = answer
        
        end_time = time.time()
        execution_time = end_time - start_time
        print(f"\n重新预测完成！执行时间: {execution_time:.2f} seconds")
        
        # 保存到原来的pkl文件
        print(f'保存到pkl文件: {file_pkl}')
        pickle.dump((df, list_prediction_answer), open(file_pkl, 'wb'))
    
    print('\nOK.')