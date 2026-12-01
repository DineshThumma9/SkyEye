from pathlib import Path

root = Path("/kaggle/input")
for p in sorted(root.rglob("*")):
    if p.is_dir():
        print("DIR ", p)
    else:
        print("FILE", p, p.stat().st_size)
