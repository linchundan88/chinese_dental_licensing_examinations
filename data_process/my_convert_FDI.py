'''
将所有包含牙齿编号符号的行转换为FDI格式
'''

import pandas as pd
import re
from pathlib import Path


def convert_to_fdi(text):
    if pd.isna(text):
        return text
    
    text = str(text)
    
    # 定义象限映射
    # ┘ 表示上颌右侧 (Upper Right) -> FDI象限 1
    # └ 表示上颌左侧 (Upper Left) -> FDI象限 2
    # ┐ 表示下颌右侧 (Lower Right) -> FDI象限 4
    # ┌ 表示下颌左侧 (Lower Left) -> FDI象限 3
    quadrant_map = {
        '┘': '1',  # 上颌右侧
        '└': '2',  # 上颌左侧
        '┌': '3',  # 下颌左侧
        '┐': '4'   # 下颌右侧
    }
    
    # 模式：象限符号 + 牙齿数字（1-8）
    pattern = r'([┘└┌┐])([1-8])'
    
    def replace_match(match):
        quadrant_symbol = match.group(1)
        tooth_number = match.group(2)
        if quadrant_symbol in quadrant_map:
            return f"牙齿{quadrant_map[quadrant_symbol]}{tooth_number}"
        return match.group(0)
    
    converted_text = re.sub(pattern, replace_match, text)
    
    tooth_count = len(re.findall(pattern, text))
    if tooth_count > 1:
        converted_text = re.sub(r'(牙齿\d{2})(?=牙齿:)', r'\1,', converted_text)
    
    return converted_text

def main():
    path_datafile = Path(__file__).resolve().parents[1] / 'datafiles'
    input_file = path_datafile / 'Dental_Professional_Licensing_Examination.xlsx'
    output_file = path_datafile / 'Dental_Professional_Licensing_Examination_FDI.xlsx'
    output_file_only = path_datafile / 'Dental_Professional_Licensing_Examination_FDI_only.xlsx'
    
    df = pd.read_excel(input_file)
    
    columns_to_convert = ['题干', '选项A', '选项B', '选项C', '选项D', '选项E']
    tooth_pattern = r'[┘└┌┐][1-8]'
    
    df['是否包含牙齿编号'] = 0
    
    for idx, row in df.iterrows():
        has_tooth = False
        for col in columns_to_convert:
            if col in df.columns and pd.notna(row[col]):
                if re.search(tooth_pattern, str(row[col])):
                    has_tooth = True
                    break
        if has_tooth:
            df.at[idx, '是否包含牙齿编号'] = 1
    
    for col in columns_to_convert:
        if col in df.columns:
            df[col] = df[col].apply(convert_to_fdi)
    
    if '答案解析' in df.columns:
        df.drop('答案解析', axis=1, inplace=True)
    
    df.to_excel(output_file, index=False)
    print(f"转换完成！结果已保存到 {output_file}")
    
    df_only = df[df['是否包含牙齿编号'] == 1]
    df_only.to_excel(output_file_only, index=False)
    print(f"只包含牙齿编号的记录已保存到 {output_file_only}")


if __name__ == '__main__':
    main()