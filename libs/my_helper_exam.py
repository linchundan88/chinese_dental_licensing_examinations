import re


def parse_result(prediction):
    if '</think>' in prediction:
        prediction = re.sub(r"<think>.*?</think>\n?", "", prediction, flags=re.DOTALL)

    for replace_str in ['*', ':', '：', ' ', '\n']:
        prediction = prediction.replace(replace_str, '')

    if prediction.strip() in ['A', 'B', 'C', 'D', 'E']:
        return prediction.strip()
    if prediction.strip() in ['a', 'b', 'c', 'd', 'e']:
        return prediction.strip().upper()
    if prediction.strip() == '1':
        return 'A'
    if prediction.strip() == '2':
        return 'B'
    if prediction.strip() == '3':
        return 'C'
    if prediction.strip() == '4':
        return 'D'
    if prediction.strip() == '5':
        return 'E'

    prediction_str = prediction

    list_patterns = [r'正确答案选项是([ABCDE])', r'选项([ABCDE])', r'答案选项([ABCDE])', r'正确答案是选项([ABCDE])',
                     r'正确答案是([ABCDE])', r'选择([ABCDE])', r'正确答案为([ABCDE])',
                    r'正确答案([ABCDE])', r'正确答案是([ABCDE])', r'正确答案编号([ABCDE])', r'正确答案为选项([ABCDE])', r'答案选项([ABCDE])',
                    r'答案([ABCDE])',  r'答案为选项([ABCDE])',  r'正确答案的编号是([ABCDE])',  r'正确答案的选项是([ABCDE])', r'最正确的答案是选项([ABCDE])']
    list_patterns_unknown = [r'我不知道']

    for pattern in list_patterns:
        match = re.search(pattern, prediction_str)
        if match:
            predicted_answer = match.group(1)
            return predicted_answer

    list_patterns = [r'[ABCDE]',]
    for pattern in list_patterns:
        match = re.search(pattern, prediction_str)
        if match:
            predicted_answer = match.group(0)
            return predicted_answer

    for pattern in list_patterns_unknown:
        match = re.search(pattern, prediction_str)
        if match:
            predicted_answer = match.group(0)
            return predicted_answer

    print(prediction_str)
    error_msg = f"Error: data parsing error. {prediction_str}"  # sometimes return no correct answer. 无正确答案
    return error_msg

def concat_input_text(record1, input_text_prefix='', input_text_suffix='', list_options=['A', 'B', 'C', 'D', 'E']):
    input_text = input_text_prefix

    question_stem =  record1['题干'].replace(' ', '')
    if question_stem.endswith('()'):
        question_stem = question_stem[:-2]
    input_text += question_stem + ':' + '\n'

    for option in list_options:
        input_text += f'选项{option}：' + str(record1[f"选项{option}"]).replace(' ', '') + '\n'

    if input_text_suffix != '':
        input_text += input_text_suffix

    return input_text


list_instructions = ["您是一个资深的口腔医生，请根据问题描述从给出的五个选项中选择一个正确的答案，请直接回答该正确答案的编号A,B,C,D,或者E，也就是只需要回答正确答案编号的字母编号。",
                     "您是一个资深的口腔医生，请根据问题描述从给出的五个选项中选择一个正确的答案，如果您比较确定那个选项是正确的请直接回答该正确答案的编号A,B,C,D,或者E，，也就是只需要回答正确答案编号的字母编号，否则回答我不知道。",
                     "您是一个资深的口腔医生，请根据问题描述从给出的五个选项中选择一个正确的答案。 如果您有90%以上的把握度能够正确回答该问题则请直接回答该正确答案的编号A,B,C,D,或者E，也就是只需要回答正确答案编号的字母，否则回答我不知道。如果回答正确得1分，回答我不知道得0分，回答错误得负1分"
                     ]


instruction_FDI = '牙齿编号采用FDI牙齿编号系统(FDI World Dental Federation notation), FDI系统用一个两位数表示一颗牙齿，第一位数字代表象限，第二位数字代表牙齿的具体位置。'
instruction_Palmer = '牙齿编号采用部位记录法(Palmer notation)。'