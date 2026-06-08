'''
题目类型	题干	选项A	选项B	选项C	选项D	选项E	答案	答案解析

'''
import pandas as pd
from pathlib import Path
import os

if __name__ == '__main__':

    df = pd.read_excel(Path(__file__).resolve().parents[1] / 'datafiles' / f'Dental_Professional_Licensing_Examination.xlsx')
    list_options = ['A', 'B', 'C', 'D', 'E']

    # 获取试卷编号字段不同值的数目
    unique_count = df['试卷编号'].nunique()

    # 创建输出目录
    output_dir = Path(__file__).resolve().parents[1] / 'datafiles'
    output_dir.mkdir(exist_ok=True)

    for exam_id in range(1, unique_count+1):
        print(f'试卷编号: {exam_id}')
            
        # 获取当前试卷编号的数据
        exam_df = df[df['试卷编号'] == exam_id]

        unit_count = exam_df['单元编号'].nunique()

        questin_no = 1
        text1 = ''

        for unit_id in range(1, unique_count + 1):
            unit_df = exam_df[exam_df['单元编号'] == unit_id]

            for index, row in unit_df.iterrows():
                text1 +=  f'单元编号: {unit_id} ' + f'试题编号: {questin_no} ' + '\n'
                text1 += row['题干'].replace(' ', '') + ':' + '\n'
                for option in list_options:
                    text1 += f'选项{option}：' + str(row[f"选项{option}"]).replace(' ', '') + '\n'

                text1 +=  '答案:' + f"{row['答案']}" + '\n'
                text1 += '\n'

                questin_no += 1

        # 保存文本到文件
        output_file = output_dir / f'exam_{exam_id}.txt'
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text1)
        print(f'已保存到: {output_file}')

print('OK')