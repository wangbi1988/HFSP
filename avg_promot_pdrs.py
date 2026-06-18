import pandas as pd
import numpy as np

# Excel 文件路径
file_path = "results1.xlsx"

# 读取 Excel 文件中的所有 sheet 名
xls = pd.ExcelFile(file_path)
sheet_names = xls.sheet_names  # 得到 sheet 名列表

X_percent_all_scales = []

for sheet in sheet_names:
    # 读取当前 sheet
    df = pd.read_excel(file_path, sheet_name=sheet)
    
    # 第一列是 Ours
    ours = df.iloc[:, 0].values      # shape (100,)
    
    # 后面 9 列是 PDRs
    pdrs = df.iloc[:, 1:].values     # shape (100, 9)
    
    # 对 100 次重复取平均，再对 9 个 PDR 取平均
    ours_avg = np.mean(ours)
    pdr_avg = np.mean(np.mean(pdrs, axis=0))
    
    # 计算减少百分比
    X = (pdr_avg - ours_avg) / pdr_avg * 100
    X_percent_all_scales.append(X)

# 输出每个规模的改善百分比
for sheet, X in zip(sheet_names, X_percent_all_scales):
    print(f"{sheet}: Reduction vs PDR = {X:.2f}%")

# 如果需要整体平均
overall_X = np.mean(X_percent_all_scales)
print(f"Overall reduction vs PDR across all scales: {overall_X:.2f}%")
