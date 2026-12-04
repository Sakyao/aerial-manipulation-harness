"""Reuse compiled rigid-body kernels across changes to MPC weights/horizon."""
from pathlib import Path
import fcntl
import hashlib
import shutil
from acados_template import AcadosOcpSolver


def make_solver(ocp,directory,model_signature):
    directory=Path(directory)
    complete=directory/'built.json'
    if not complete.exists():
        kernels=directory.parent/'model_objects'/model_signature
        kernels.mkdir(parents=True,exist_ok=True)
        with (kernels/'kernel.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            AcadosOcpSolver.generate(ocp,verbose=False)
            model_directory=Path(ocp.code_export_directory)/(ocp.model.name+'_model')
            for source in model_directory.glob('*.c'):
                key=hashlib.sha256(source.read_bytes()).hexdigest()
                cached=kernels/(key+'.o')
                if cached.exists():
                    # New mtime tells make that this validated object is up to date.
                    shutil.copyfile(cached,source.with_suffix('.o'))
            AcadosOcpSolver.build(ocp.code_export_directory,verbose=False)
            for source in model_directory.glob('*.c'):
                key=hashlib.sha256(source.read_bytes()).hexdigest()
                obj=source.with_suffix('.o')
                if obj.exists():shutil.copyfile(obj,kernels/(key+'.o'))
    return AcadosOcpSolver(ocp,generate=False,build=False,verbose=False)
