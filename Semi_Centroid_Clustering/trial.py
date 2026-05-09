import glob
# 找到第一个 data 文件
fp = glob.glob('diabetes/Diabetes-Data/data-*')[0]
print("文件路径：", fp)
with open(fp) as f:
    for _ in range(5):
        print(f.readline().strip())