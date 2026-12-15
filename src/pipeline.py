"""Generation may run independently; wait for its committed cohort, then fit."""
from pathlib import Path
import os,sys,time,subprocess
ROOT=Path(__file__).resolve().parent
def main():
    began=time.monotonic()
    while not (ROOT/'dataset/complete.json').exists():
        if time.monotonic()-began>4*3600:raise RuntimeError('Generation has not committed its dataset; training remains blocked.')
        time.sleep(10)
    subprocess.run([sys.executable,str(ROOT/'prepare_data.py')],check=True)
    subprocess.run([sys.executable,str(ROOT/'run_study.py'),'4'],check=True)
if __name__=='__main__':main()
