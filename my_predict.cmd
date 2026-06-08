@echo off
REM my_predict.cmd

set data_file=Dental_Professional_Licensing_Examination_FDI_only
REM set data_file=Professional_Licensing_Examination

set list_model_name=doubao-seed-2-0-pro-260215 gemini-3.5-flash deepseek-v4-pro qwen3.7-max gpt-5.4

for %%m in (%list_model_name%) do (
    python ./my_predict.py --model_name %%m --data_file %data_file% --max_workers 1
)

set data_file=Dental_Professional_Licensing_Examination_only_numbering
for %%m in (%list_model_name%) do (
    python ./my_predict.py --model_name %%m --data_file %data_file% --max_workers 1
)
