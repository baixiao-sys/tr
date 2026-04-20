from pathlib import Path

# 所有txt所在文件夹
folder = Path("../prepare")

# 读取所有txt并合并
total = ""
for txt_file in sorted(folder.glob("*.txt")):
    total += txt_file.read_text(encoding="utf-8") + "\n"

# 保存
Path("all_txt.txt").write_text(total, encoding="utf-8")