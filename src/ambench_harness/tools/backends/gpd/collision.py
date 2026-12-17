"""OpenRAVE collision worker isolated from Isaac's C++ runtime."""
import os
import subprocess
from functools import lru_cache
from io import StringIO

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def write_mesh(f, vertices):
    h = ConvexHull(vertices)
    v = vertices[h.vertices]
    idx = np.empty(len(vertices), dtype=int)
    idx[h.vertices] = np.arange(len(v))
    faces = idx[h.simplices]
    a, b, c = v[faces].transpose(1, 0, 2)
    reverse = (np.cross(b-a, c-a) * h.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    print(0, len(v), len(faces), file=f)
    np.savetxt(f, v)
    np.savetxt(f, faces, fmt="%d")
    np.savetxt(f, -h.equations)


@lru_cache(maxsize=2)
def model(bot):
    names = list(bot.mesh)
    f = StringIO()
    for vertices in bot.mesh.values():
        write_mesh(f, vertices)
    pairs = [(a, b) for i, a in enumerate(bot.names) for b in bot.names[i+2:]
             if a in names and b in names and not (a == bot.palm and b in bot.names[-2:])]
    for name, primitive, _ in getattr(bot, "chassis", ()):
        height = getattr(primitive, "halfLength", 0.) * 2
        print(2 if height else 1, primitive.radius, height, file=f)
        names.append(name)
        pairs.extend((name, b) for b in bot.names[3:])
    for a, b in pairs:
        print(names.index(a), names.index(b), file=f)
    return names, pairs, f.getvalue()


def centers(points, voxel):
    keys = np.floor((points - points.min(axis=0)) / voxel).astype(np.int64)
    _, inv, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(inv.ravel(), weights=x)/count for x in points.T])


class Checker:
    def __init__(self, root):
        self.root = root
        self.proc = None

    def start(self, bot, cloud, voxel):
        self.names, pairs, data = model(bot)
        self.hits = self.names + [a+"+"+b for a, b in pairs]
        points = centers(cloud, voxel)
        paths = ("build/plugins/oderave", "build/src/libopenrave", "build/src/libopenrave-core",
                 "env/usr/lib/x86_64-linux-gnu")
        env = dict(os.environ, LD_LIBRARY_PATH=":".join(str(self.root / p) for p in paths),
                   OPENRAVE_PLUGINS=str(self.root / paths[0]))
        self.proc = subprocess.Popen([self.root / "bin/check", "oderave"], text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        f = self.proc.stdin
        print(len(self.names), len(pairs), len(points), file=f)
        f.write(data)
        np.savetxt(f, points)
        f.flush()
        if self.proc.stdout.readline().strip() != "ready":
            raise RuntimeError("OpenRAVE failed to initialize")

    def hit(self, poses):
        f = self.proc.stdin
        print(len(poses), file=f)
        for name, t in poses.items():
            q = Rotation.from_matrix(t[:3, :3]).as_quat()
            print(self.names.index(name), q[3], *q[:3], *t[:3, 3], file=f)
        f.flush()
        idx = int(self.proc.stdout.readline())
        if not -1 <= idx < len(self.hits):
            raise RuntimeError("Invalid OpenRAVE result")
        return None if idx == -1 else self.hits[idx]

    def close(self):
        if self.proc is None:
            return
        with self.proc as proc:
            if proc.poll() is None:
                print(0, file=proc.stdin, flush=True)
            if proc.wait():
                raise RuntimeError("OpenRAVE checker exited abnormally")
