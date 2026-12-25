"""运行完整流程，所有选项均传给 experiment.py。"""
import sys
import subprocess
from pathlib import Path
import argparse


def run(script, *args):
    cmd = [sys.executable, "-B", str(Path(__file__).with_name(script)), *args]
    subprocess.run(cmd, check=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--out", default="results")
    parser.add_argument("--mode", default="all")
    args, _ = parser.parse_known_args()
    if "-h" in sys.argv or "--help" in sys.argv:
        run("experiment.py", "--help")
    else:
        run("test_experiment.py")
        run("experiment.py", *sys.argv[1:])
        if args.mode != "train":
            run("verify.py", args.out)
            run("diagnostics.py", args.out)
