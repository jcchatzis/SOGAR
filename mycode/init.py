import subprocess
import sys
import time
import os

def main():
    t0 = time.time()
    py = sys.executable
    os.makedirs("sogar", exist_ok=True)
    with open("init.log", 'w', buffering=1) as LOGF:
        print(" - create metadata")
        subprocess.run([py, "-u", 'prepare.py'], stdout=LOGF)
        print(" - create context and binarized data")
        subprocess.run([py, "-u", 'binarizer.py', '--force'], stdout=LOGF)
        print(" - create actions")
        subprocess.run([py, "-u", 'actions.py', '--all', '--combination-mode', 'both', '--categorical-mode', '1',], stdout=LOGF)
    print(f"\n   init in {time.time() - t0:.2f}s")

if __name__ == '__main__':
    main()
