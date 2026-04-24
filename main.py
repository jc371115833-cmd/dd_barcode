import sys
import os

# 将 src 目录添加到系统环境变量中，这样 python .\main.py 就能找到 src 下的 dd_barcode 包了
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from dd_barcode.cli import main

if __name__ == "__main__":
    sys.exit(main())
