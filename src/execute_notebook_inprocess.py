"""Execute real notebook cells with IPython and capture rich output without sockets.

Useful in environments that cannot launch a socket-bound Jupyter kernel. This
does not insert prewritten outputs: every code cell is actually executed in one
persistent InteractiveShell namespace, and errors stop the run.
"""
from pathlib import Path
import argparse,os,time,base64,traceback
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--notebook',required=True);ap.add_argument('--workdir',required=True);args=ap.parse_args()
    path=Path(args.notebook).resolve();work=Path(args.workdir).resolve();nb=nbformat.read(path,as_version=4);shell=InteractiveShell.instance();os.chdir(work);counter=0
    for index,cell in enumerate(nb.cells):
        if cell.cell_type!='code':continue
        counter+=1;started=time.perf_counter()
        with capture_output(stdout=True,stderr=True,display=True) as captured:
            result=shell.run_cell(cell.source,store_history=True,silent=False)
        outputs=[]
        for name,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
            if value:outputs.append(nbformat.v4.new_output('stream',name=name,text=value))
        for output in captured.outputs:
            data={k:(base64.b64encode(v).decode() if isinstance(v,bytes) else v) for k,v in output.data.items()}
            outputs.append(nbformat.v4.new_output('display_data',data=data,metadata=output.metadata))
        cell.execution_count=counter;cell.outputs=outputs
        cell.metadata['execution']={'duration_seconds':f'{time.perf_counter()-started:.6f}','engine':'IPython InteractiveShell in process'}
        error=result.error_before_exec or result.error_in_exec
        if error:
            cell.outputs.append(nbformat.v4.new_output('error',ename=type(error).__name__,evalue=str(error),traceback=traceback.format_exception(error)))
            nb.metadata['execution_status']='failed';nbformat.write(nb,path);raise error
        nbformat.write(nb,path);print(f'Executed code cell {counter} (notebook index {index}) in {time.perf_counter()-started:.2f}s',flush=True)
    nb.metadata['execution_status']='completed';nb.metadata['execution_engine']='IPython InteractiveShell in process; real cells and rich outputs; no socket kernel'
    nb.metadata['execution_scope']='Local CPU replay and all default analysis cells executed. Colab upload/Drive branches and optional fresh training/regeneration were not requested in this run.'
    nbformat.validate(nb);nbformat.write(nb,path)
    print(f'COMPLETE: {counter} code cells; {sum(len(c.get("outputs",[])) for c in nb.cells)} outputs; no errors.',flush=True)
if __name__=='__main__':main()
