"""Optional LKH ATSP adapter for the frontier tour.

FUEL delegates the global frontier ordering to LKH.  The solver is an optional external
binary: when it is unavailable the caller keeps the deterministic Python fallback, so the
exploration stack still runs on machines without LKH.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


class LkhTspSolver:
    def __init__(self, binary=None):
        self.binary = self.resolveBinary(binary)

    @staticmethod
    def resolveBinary(binary=None):
        candidates = []
        if binary:
            candidates.append(str(binary))
        override = os.environ.get("AMG_LKH_BIN")
        if override:
            candidates.append(override)
        found = shutil.which("LKH")
        if found:
            candidates.append(found)
        candidates.append(str(Path(__file__).resolve().parents[3] / "build" / "LKH"))
        for candidate in candidates:
            path = Path(candidate)
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
        return None

    def available(self):
        return self.binary is not None

    def solve(self, matrix, timeout=2.0):
        if not self.available():
            return None
        matrix = [[float(value) for value in row] for row in matrix]
        dimension = len(matrix)
        if dimension < 2 or any(len(row) != dimension for row in matrix):
            return None
        with tempfile.TemporaryDirectory(prefix="amg_lkh_") as directory:
            problem = Path(directory) / "tour.tsp"
            tour = Path(directory) / "tour.txt"
            parameter = Path(directory) / "tour.par"
            lines = [
                "NAME : amg_tour",
                "TYPE : ATSP",
                "DIMENSION : {}".format(dimension),
                "EDGE_WEIGHT_TYPE : EXPLICIT",
                "EDGE_WEIGHT_FORMAT : FULL_MATRIX",
                "EDGE_WEIGHT_SECTION",
            ]
            for row in matrix:
                lines.append(" ".join(str(int(round(value * 100.0))) for value in row))
            lines.append("EOF")
            problem.write_text("\n".join(lines) + "\n")
            parameter.write_text(
                "PROBLEM_FILE = {}\n"
                "GAIN23 = NO\n"
                "OUTPUT_TOUR_FILE = {}\n"
                "RUNS = 1\n".format(problem, tour))
            try:
                subprocess.run(
                    [self.binary, str(parameter)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=float(timeout))
            except (OSError, subprocess.SubprocessError):
                return None
            if not tour.exists():
                return None
            values = []
            inTour = False
            for line in tour.read_text().splitlines():
                stripped = line.strip()
                if stripped == "TOUR_SECTION":
                    inTour = True
                    continue
                if not inTour:
                    continue
                if stripped in ("-1", "EOF", ""):
                    if stripped == "-1":
                        break
                    continue
                try:
                    values.append(int(stripped))
                except ValueError:
                    continue
            order = []
            for value in values:
                if value == 1:
                    continue
                if value == -1:
                    break
                index = int(value) - 2
                if 0 <= index < dimension - 1 and index not in order:
                    order.append(index)
            if len(order) != dimension - 1:
                return None
            return order
