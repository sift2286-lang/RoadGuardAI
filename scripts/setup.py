import subprocess
import sys


def run(script):
    subprocess.run([sys.executable, script], check=True)


if __name__ == "__main__":
    run("scripts/download_dataset.py")
    run("scripts/prepare_dataset.py")
    run("scripts/train.py")
