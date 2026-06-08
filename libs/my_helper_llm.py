from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

def get_llm_client(model_name, timeout=30):

    if model_name in ['qwen-max',  'qwen3-max', 'deepseek-v3.1', 'deepseek-v3.2', 'qwen-plus', 'qwen3.5-plus',
        'qwen3.7-max-2026-05-20', 'qwen3.7-max']:
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_ali"),
            api_key=os.getenv("API_KEY_ALI"),
            timeout=timeout
        )
    elif model_name in [ 'gpt-3.5-turbo-instruct', 'gpt-3.5-turbo', 'gpt-4', 'gpt-5', 
        'gpt-5.1', 'gpt-5.1-chat-latest', 'gpt-5.2-chat-latest', 'gpt-5.2',
                       'gemini-2.5-pro', 'gemini-2.5-pro-thinking', 'gemini-3-pro-preview', 'gemini-3.1-pro-preview',  'gemini-3.5-pro-preview',#
                         'doubao-seed-1.6', 'doubao-seed-1-8-251228','doubao-seed-2-0-pro-260215',
                         'deepseek-v3', 'deepseek-v3.2',
                        'claude-sonnet-4-5']:
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_ZZZ"),
            api_key=os.getenv("API_KEY_ZZZ"),
            timeout=timeout
        )
    elif model_name in ['gemini-3.5-flash']:  # zhizengzeng platform does not support this model so far.
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_JIEKOU"),
            api_key=os.getenv("API_KEY_JIEKOU"),
            timeout=timeout
        )

    elif model_name in ['gpt-5.4', 'gpt-5.4-pro',  'gpt-5.5']:
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_XUEDINGMAO"),
            api_key=os.getenv("API_KEY_XUEDINGMAO"),
            timeout=timeout
        )

    # elif model_name in ['doubao-seed-2-0-pro-260215']:
    #     client = OpenAI(
    #         base_url=os.getenv("SERVICE_URL_HUOSHAN"),
    #         api_key=os.getenv("API_KEY_HUOSHAN"),
    #     )


    elif model_name in ['deepseek-v4-pro',  'deepseek-v4-flash']:
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_DEEPSEEK"),
            api_key=os.getenv("API_KEY_DEEPSEEK"),
            timeout=timeout
        )
    else:  # locally deployed models using ollama
        client = OpenAI(
            base_url=os.getenv("SERVICE_URL_LOCAL"),
            api_key='ollama',  # required, but unused
            timeout=timeout
        )

    return client


def process_llm_prediction(chat_client, model_name, str_instruction, input_text,
                           temperature=-1, max_completion_tokens=-1, index=-1):
    try:
        api_params = {
            'model': model_name,
            'messages': [{'role': 'system', 'content': str_instruction},
                          {'role': 'user', 'content': input_text}],
        }

        if max_completion_tokens > 0:
            api_params['temperature'] = temperature
        if max_completion_tokens > 0:
            api_params['max_completion_tokens'] = max_completion_tokens
        
        completion = chat_client.chat.completions.create(**api_params)
    except Exception as e:
        error_msg = f"System Error: {e}"
        return error_msg

    if completion.choices is None:
        return 'Error: completion.choices is None'

    prediction = completion.choices[0].message.content

    if prediction == '':
        prediction = 'System Error: empty str'

    if index == -1:
        return prediction
    else:
        return index, prediction