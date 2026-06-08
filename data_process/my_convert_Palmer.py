import pandas as pd
import re
from pathlib import Path

def convert_to_palmer(text):
    if pd.isna(text):
        return text
    
    text = str(text)
    
    # 模式：┘或┐后面跟一个数字，将数字放到符号前面
    # 例如：┘4 -> 4┘, ┐5 -> 5┐
    pattern = r'([┘┐])(\d)'
    
    def replace_match(match):
        symbol = match.group(1)
        number = match.group(2)
        return f"{number}{symbol}"
    
    converted_text = re.sub(pattern, replace_match, text)
    return converted_text

def has_tooth_numbering(text):
    if pd.isna(text):
        return False
    return any(symbol in str(text) for symbol in ['┘', '└', '┐', '┌'])

def main():
    base_dir = Path(__file__).resolve().parents[1]
    input_file = base_dir / 'datafiles' / 'Dental_Professional_Licensing_Examination.xlsx'
    output_file = base_dir / 'datafiles' / 'Dental_Professional_Licensing_Examination_Palmer.xlsx'
    
    df = pd.read_excel(input_file)
    
    columns_to_convert = ['题干', '选项A', '选项B', '选项C', '选项D', '选项E']
    
    for col in columns_to_convert:
        if col in df.columns:
            df[col] = df[col].apply(convert_to_palmer)
    
    df['是否包含牙齿编号'] = df[columns_to_convert].apply(
        lambda row: 1 if any(has_tooth_numbering(val) for val in row) else 0, axis=1
    )
    
    df.to_excel(output_file, index=False)
    print(f"转换完成！结果已保存到 {output_file}")

if __name__ == '__main__':
    main()
