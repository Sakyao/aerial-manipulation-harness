"""Compile or use a single-call C adapter for the prebuilt X650 acados OCP."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import arc_ocp as ocp

_LIB = "libx650_step" + (".dylib" if sys.platform == "darwin" else ".so")
_SOURCE = Path(__file__).with_suffix(".c")
_STATES = (ocp.N + 1) * ocp.NX


def build(directory):
    """Compile just the RTI adapter, reusing the OCP's acados headers and library."""
    root = Path(directory).resolve()
    spec = json.loads((root / f"{ocp.NAME}.json").read_text())
    paths = spec.get("code_gen_options", spec)
    include, lib = Path(paths["acados_include_path"]), Path(paths["acados_lib_path"])
    generated = root / "c_generated_code"
    includes = [generated, include, include/"acados", include/"blasfeo/include", include/"hpipm/include"]
    output = root / _LIB
    subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-fPIC", "-O3", "-ffp-contract=off",
                    "-dynamiclib" if sys.platform == "darwin" else "-shared",
                    f"-DARC_DT={ocp.DT}", f"-DARC_GRAVITY={ocp.GRAVITY}",
                    *(f"-I{path}" for path in includes), str(_SOURCE),
                    f"-L{lib}", f"-Wl,-rpath,{lib}", "-lacados", "-lm", "-o", str(output)],
                   check=True)
    return output


def _array(a, shape):
    v = np.asarray(a, dtype=np.float64, order="C")
    if v.shape != shape:
        raise ValueError(f"Expected shape {shape}, received {v.shape}")
    return v if v.flags.aligned else v.copy()


class _NativeSolver:
    """Own the validated acados capsule. Only one caller may use it at a time."""

    def __init__(self, solver, lib):
        self._solver = solver
        self._solve = getattr(solver.shared_lib, f"{ocp.NAME}_acados_solve")
        self._step = lib.x650_step
        ptr = ct.c_void_p
        self._step.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ptr, ct.c_double, ptr, ptr,
                               ct.c_double, ct.POINTER(ct.c_int64)]
        self._step.restype = ct.c_int
        self._primal = np.empty(_STATES + ocp.N*ocp.NU, dtype=np.float64)
        self._elapsed = ct.c_int64()
        self._warm = False

    def reset(self):
        self._solver.reset()
        self._warm = False

    def solve_native(self, state, target13, mass, inertia, offset, dt):
        x = _array(state, (ocp.NX,))
        ref = _array(target13, (ocp.NX,))
        tensor = _array(inertia, (3, 3))
        arm = _array(offset, (3,))
        status = self._step(self._solver.capsule, self._solve, self._primal.ctypes.data, self._warm,
                            x.ctypes.data, ref.ctypes.data, mass, tensor.ctypes.data, arm.ctypes.data,
                            dt, ct.byref(self._elapsed))
        if status == -1:
            raise ValueError("Invalid state, references, mass, inertia, offset or dt for X650 native solve")
        self._warm = status == 0
        # Never expose a stale action on error or alias the next warm start.
        u = self._primal[_STATES:_STATES+ocp.NU].copy() if not status else np.full(ocp.NU, np.nan)
        return status, self._elapsed.value, u


def load_native(directory):
    """Load explicitly compiled code, never compile or fall back at runtime."""
    from .arc_nmpc import load_solver

    root = Path(directory).resolve()
    library = root / _LIB
    if not library.is_file():
        raise FileNotFoundError(f"Missing {library}. Compile with x650.arc_native --build {root}")
    solver = load_solver(root)
    return _NativeSolver(solver, ct.CDLL(str(library)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path, help="Existing x650.arc_ocp output directory")
    print(build(parser.parse_args().build))
