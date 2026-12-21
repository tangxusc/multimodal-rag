"""校验覆盖率门槛：行 >=80%，分支 >=90%。

用法：
    .venv/bin/python -m pytest              # 先跑测试，生成 .coverage
    .venv/bin/python check_coverage.py      # 再校验分支门槛
"""
import json
import subprocess
import sys

LINE_MIN = 80
BRANCH_MIN = 90


def main():
    # 从已有的 .coverage 生成 json，不重跑测试
    subprocess.run(
        [sys.executable, "-m", "coverage", "json", "-o", "/tmp/mmrag_cov.json", "-q"],
        check=True,
    )
    with open("/tmp/mmrag_cov.json") as f:
        data = json.load(f)

    lines = lines_ok = 0
    branches = branches_ok = 0
    for info in data["files"].values():
        s = info["summary"]
        lines += s["num_statements"]
        lines_ok += s["covered_lines"]
        branches += s["num_branches"]
        branches_ok += s["covered_branches"]

    line_pct = 100 * lines_ok / lines if lines else 100
    branch_pct = 100 * branches_ok / branches if branches else 100

    print(f"行覆盖率:   {lines_ok}/{lines} = {line_pct:.1f}%  门槛 {LINE_MIN}%")
    print(f"分支覆盖率: {branches_ok}/{branches} = {branch_pct:.1f}%  门槛 {BRANCH_MIN}%")

    ok = line_pct >= LINE_MIN and branch_pct >= BRANCH_MIN
    if not ok:
        print("覆盖率未达标")
        sys.exit(1)
    print("覆盖率达标")


if __name__ == "__main__":
    main()
