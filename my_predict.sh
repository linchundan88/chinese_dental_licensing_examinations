#!/bin/bash

# bash my_predict.sh > result.txt

# Professional_Licensing_Examination
# Dental_Professional_Licensing_Examination_only_numbering Dental_Professional_Licensing_Examination_FDI_only
data_file="Dental_Professional_Licensing_Examination_FDI_only"
#data_file="Professional_Licensing_Examination"


for model_name in "doubao-seed-2-0-pro-260215", "gemini-3.5-flash", "deepseek-v4-pro", "qwen3.7-max", "gpt-5.4" "gpt-5.5"
 do
  python ./my_predict.py --model_name ${model_name} --data_file ${data_file} --max_workers 1
done

data_file="Dental_Professional_Licensing_Examination_only_numbering"
for model_name in "gemini-3.5-flash"
 do
  python ./my_predict.py --model_name ${model_name} --data_file ${data_file} --max_workers 1
done


