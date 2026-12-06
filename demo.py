"""Demo: the whole SOGAR pipeline (sogar.py) with LightGBM on the attrition dataset.

Run (from any folder):
  python demo.py                    # all folds, device auto
  python demo.py --fold 1           # only fold 1
  python demo.py --device cpu       # other sogar.py options are passed on (--device, --fold, --debug)
Same as: python sogar.py --model lightgbm attrition [options]; the log is results/sogar/attrition/lightgbm/sogar.log
"""
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
  # sogar.py runs in its own process, so its console output (also the C++ solver's) is exactly as when run directly
  cmd = [sys.executable, os.path.join(SCRIPT_DIR, 'sogar.py'), '--model', 'lightgbm', 'attrition', *sys.argv[1:]]
  sys.exit(subprocess.call(cmd))


if __name__ == '__main__':
  main()
