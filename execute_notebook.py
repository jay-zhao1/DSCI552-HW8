import os,sys
os.environ['MPLBACKEND']='Agg'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
if __name__=='__main__':
    nb=nbformat.read('DSCI552_HW8.ipynb',as_version=4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    client=NotebookClient(nb,timeout=None,km=km,resources={'metadata':{'path':os.getcwd()}},allow_errors=False)
    try: client.execute()
    finally: nbformat.write(nb,'DSCI552_HW8.ipynb')
    print('Notebook execution complete',flush=True)
