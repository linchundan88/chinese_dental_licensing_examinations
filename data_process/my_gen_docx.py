'''
生成试卷Word文档
读取 Dental_Professional_Licensing_Examination_FDI_only.xlsx，生成标准试卷格式的Word文档
'''

import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path


def concat_input_text(record1, list_options=['A', 'B', 'C', 'D', 'E']):
    """
    参照 my_helper_exam.py 中的 concat_input_text 函数格式
    """
    question_stem = record1['题干'].replace(' ', '')
    if question_stem.endswith('()'):
        question_stem = question_stem[:-2]
    
    text = question_stem
    
    for option in list_options:
        option_text = str(record1[f"选项{option}"]).replace(' ', '')
        text += f'\n选项{option}：{option_text}'
    
    return text


def generate_exam_docx(input_file, output_file):
    """
    生成试卷Word文档
    
    Parameters:
    input_file (str): Excel文件路径
    output_file (str): 输出Word文件路径
    """
    # 读取Excel文件
    df = pd.read_excel(input_file)
    print(f"读取文件: {input_file}")
    print(f"共 {len(df)} 道题目")
    
    # 创建Word文档
    doc = Document()
    
    # 设置页面布局
    section = doc.sections[0]
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(1.5)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    
    # 添加标题
    title = doc.add_heading('口腔执业医师资格考试模拟试卷', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    

    # 添加说明
    doc.add_heading('答题说明', level=1)
    instructions = doc.add_paragraph()
    instructions.add_run('1. 本试卷共包含 ')
    instructions.add_run(str(len(df))).bold = True
    instructions.add_run(' 道选择题。\n')
    instructions.add_run('2. 每题有五个备选答案，请选择一个最佳答案。\n')
    instructions.add_run('牙位采用FDI牙位表示法')
    
    # 添加题目列表
    doc.add_heading('试题', level=1)
    
    list_options = ['A', 'B', 'C', 'D', 'E']
    
    for idx, (_, record) in enumerate(df.iterrows(), 1):
        # 题目信息（试卷编号、单元编号、试题编号、题目类型）
        info_paragraph = doc.add_paragraph()
        info_text = f'【试卷编号】{record["试卷编号"]}  【单元编号】{record["单元编号"]}  【试题编号】{record["试题编号"]}  【题目类型】{record["题目类型"]}'
        info_paragraph.add_run(info_text).font.size = Pt(9)
        info_paragraph.add_run('\n')
        
        # 题目编号
        question_paragraph = doc.add_paragraph()
        question_paragraph.add_run(f'{idx}. ').bold = True
        
        # 题目内容
        question_content = concat_input_text(record, list_options)
        question_lines = question_content.split('\n')
        
        # 添加题干
        question_paragraph.add_run(question_lines[0])
        
        # 添加选项（每个选项单独一行）
        for option_line in question_lines[1:]:
            doc.add_paragraph(f'    {option_line}')
        
        # 添加答案
        answer_paragraph = doc.add_paragraph()
        answer_paragraph.add_run('【答案】').bold = True
        answer_paragraph.add_run(f' {record["答案"]}')
        
        # 添加分隔线
        if idx < len(df):
            doc.add_paragraph('-' * 40)
    
    # 添加答题卡部分
    doc.add_page_break()
    doc.add_heading('答题卡', level=1)
    
    # 生成答题卡表格
    answers = df['答案'].tolist()
    cols = 5
    rows = (len(answers) + cols - 1) // cols
    
    table = doc.add_table(rows=rows, cols=cols)
    table.style = 'Table Grid'
    
    for i, answer in enumerate(answers):
        row = i // cols
        col = i % cols
        cell = table.cell(row, col)
        cell.text = f'{i+1}. {answer}'
    
    # 保存文档
    doc.save(output_file)
    print(f"试卷已生成: {output_file}")


if __name__ == '__main__':
    # 设置文件路径
    base_path = Path(__file__).resolve().parent.parent
    input_file = base_path / 'datafiles' / 'Dental_Professional_Licensing_Examination_FDI_only.xlsx'
    output_file = base_path / 'datafiles' / 'Dental_Professional_Licensing_Examination_FDI_only.docx'
    
    # 检查输入文件是否存在
    if not input_file.exists():
        print(f"错误：输入文件不存在: {input_file}")
        exit(1)
    
    # 生成试卷
    generate_exam_docx(str(input_file), str(output_file))
    print("操作完成！")