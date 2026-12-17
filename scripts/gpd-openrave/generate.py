"""Generate the two analytic rotational subproblems using upstream IKFast."""
import sys
from pathlib import Path

from python import ikfast
from sympy import Symbol, cos, eye, sin


class Revolute:
    def __init__(self, i):
        self.i = i

    def GetDOFIndex(self):
        return self.i

    def IsRevolute(self, axis):
        return True

    def IsPrismatic(self, axis):
        return False


class RotationChain:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def GetDOF(self):
        return 3

    def GetJointFromDOFIndex(self, i):
        return Revolute(i)

    def GetChain(self, start, end, returnjoints):
        return [Revolute(i) for i in range(3)] if returnjoints else list(range(4))


class Wrist(ikfast.IKFastSolver):
    def buildEquationsFromRotation(self, links, target, variables, others):
        # Feed IKFast the nine entries of FK(q) - R. Its generic link splitter
        # produced an empty equation set for these translation-free chains.
        diff = self.multiplyMatrix(links)[:3, :3] - target
        return [self.trigsimp(e, variables) for e in diff]

    def forwardKinematicsChain(self, links, joints):
        variables = [Symbol("j%d" % i, real=True) for i in range(3)]
        chain = [eye(4)]
        for axis, q in zip(self.axes, variables):
            i = "XYZ".index(axis)
            a, b = (i + 1) % 3, (i + 2) % 3
            mat = eye(4)
            mat[a, a] = mat[b, b] = cos(q)
            mat[a, b], mat[b, a] = -sin(q), sin(q)
            chain.append(mat)
        return chain + [eye(4)], variables


for order in ("ZYX", "ZYZ"):
    solver = Wrist(RotationChain(), kinematicshash=order)
    solver.axes = order
    tree = solver.generateIkSolver(0, 3, freeindices=[], solvefn=ikfast.IKFastSolver.solveFullIK_Rotation3D)
    Path(sys.argv[1], order + ".cpp").write_text(solver.writeIkSolver(tree, lang="cpp"))
