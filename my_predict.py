# sys.path.append(str(Path(__file__).resolve().parent))
import pandas as pd
from dotenv import load_dotenv
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from libs.my_helper_exam import list_instructions, concat_input_text, instruction_Palmer, instruction_FDI
from libs.my_helper_llm import process_llm_prediction
parser = argparse.ArgumentParser()
# doubao-seed-2-0-pro-260215 gemini-3.5-flash deepseek-v4-pro qwen3.7-max gpt-5.4  gpt-5.5
parser.add_argument('--model_name', default='gpt-5.5')
# Professional_Licensing_Examination  Dental_Professional_Licensing_Examination_only_numbering
# Dental_Professional_Licensing_Examination_FDI Dental_Professional_Licensing_Examination_FDI_only
parser.add_argument('--data_file', default='Dental_Professional_Licensing_Examination_FDI')
parser.add_argument('--numbering_notation', default='FDI')  # FDI, Palmer or ''
parser.add_argument('--instruction_no', type=int, default=0)
parser.add_argument('--input_text_prefix', default='')
parser.add_argument('--input_text_suffix', default='')
parser.add_argument('--timeout', type=int, default=120)
# Setting the temperature and top p to 0 should make the outputs deterministic (omit the small and uncontrollable  batch effect)
# Setting the temperature to 0 in the OpenAI API instructs the model to always select the highest-probability token (greedy decoding)
# OpenAI reasoning models (including the GPT-5 and GPT-5.5 families) do not support adjustable temperature parameters.
# Their multi-pass "thinking" and verification processes require a locked temperature of 1.
parser.add_argument('--temperature', type=int, default=0)  # -1 for gpt-5.5 0 for others.
parser.add_argument('--max_completion_tokens', type=int, default=-1)   # output + reasoning    value of -1 there is no limit.
parser.add_argument('--max_workers', type=int, default=1)  # the number of threads.
args = parser.parse_args()
load_dotenv()
from libs.my_helper_llm import get_llm_client



if __name__ == '__main__':
    print('model name:', args.model_name)
    llm_client = get_llm_client(args.model_name,  timeout=args.timeout)

    print('data file:', args.data_file)
    df = pd.read_excel(Path(__file__).resolve().parent / 'datafiles' / f'{args.data_file}.xlsx')

    path_save_results = Path(__file__).resolve().parent / 'results'
    path_save_results.mkdir(exist_ok=True, parents=True)

    list_prediction_answer = []
    start_time = time.time()

    if args.max_workers == 1:      # single thread
        for (index, record) in df.iterrows():
            system_prompt = list_instructions[args.instruction_no]
            if '是否包含牙齿编号' in record and  record['是否包含牙齿编号'] == 1:
                if args.numbering_notation == 'FDI':
                    system_prompt += instruction_FDI
                elif args.numbering_notation == 'Palmer':
                    system_prompt += instruction_Palmer
                    
            user_prompt = concat_input_text(record, args.input_text_prefix, args.input_text_suffix)
            answer = process_llm_prediction(llm_client, args.model_name, system_prompt, user_prompt,
                                            args.temperature, args.max_completion_tokens)
            print(f'index:{index}:', answer)
            list_prediction_answer.append(answer)
    else:
        # The order of the questions has been scrambled.
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = []
            for index, record in df.iterrows():
                system_prompt = list_instructions[args.instruction_no]
                if '是否包含牙齿编号' in record and record['是否包含牙齿编号'] == 1:
                    if args.numbering_notation == 'FDI':
                        system_prompt += instruction_FDI
                    elif args.numbering_notation == 'Palmer':
                        system_prompt += instruction_Palmer

                user_prompt = concat_input_text(record, args.input_text_prefix, args.input_text_suffix)
                future = executor.submit(process_llm_prediction, llm_client, args.model_name, system_prompt,
                                         user_prompt, args.temperature, args.max_completion_tokens, index)
                futures.append(future)

            for future in as_completed(futures):
                index, answer = future.result()
                print(f'{index}:', answer)
                list_prediction_answer.append([index, answer])

        print('Sorting answers by index...')
        list_answers1 = sorted(list_prediction_answer, key=lambda x: x[0])
        # extract only the answers in correct order
        list_prediction_answer = [answer for index, answer in list_answers1]
        print(f'Sorted {len(list_prediction_answer)} answers')

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"execution time: {execution_time:.2f} seconds")

    file_pkl = path_save_results / f'{args.data_file}_{args.model_name.replace(":", "_")}.pkl'
    print(f'save to pkl file: {file_pkl}')
    pickle.dump((df, list_prediction_answer), open(file_pkl, 'wb'))

    print('OK.')


'''
single-threaded execution time
doubao-seed-2-0-pro-260215: 27564.59 seconds
gemini-3.5-flash: 2219.66 seconds
deepseek-v4-pro: 15268.31 seconds
qwen3.7-max: 26635.96 seconds
gpt-5.4: 6532.32 seconds
'''