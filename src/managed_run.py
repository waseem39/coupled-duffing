"""Hold an inherited filesystem lock while a long pipeline script executes."""
from pathlib import Path
import os,sys,fcntl,datetime
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('Usage: managed_run.py script.py [arguments]')
    script=ROOT/Path(sys.argv[1]).name
    lockdir=ROOT/'runtime_checks/locks';lockdir.mkdir(parents=True,exist_ok=True)
    handle=(lockdir/(script.name+'.lock')).open('a+')
    try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This pipeline script is already running; no duplicate started.')
    os.set_inheritable(handle.fileno(),True)
    print('MANAGED START',datetime.datetime.now(datetime.timezone.utc).isoformat(),script.name,sys.argv[2:],flush=True)
    os.execv(sys.executable,[sys.executable,str(script),*sys.argv[2:]])
