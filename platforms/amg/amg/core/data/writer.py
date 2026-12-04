import json
import os

import numpy as np


class ManifestWriter:
    # Append-only JSONL summary of collected episodes. Used both for reporting and for
    # resuming an interrupted collection run (already-completed indices are skipped).
    def __init__(self, path):
        self.path = path

    def completed(self):
        records = {}
        if not os.path.exists(self.path):
            return records
        with open(self.path, "r") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                records[int(record["episodeIndex"])] = record
        return records

    def completedIndices(self):
        return set(self.completed().keys())

    def append(self, record):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as handle:
            handle.write(json.dumps(record) + "\n")


class EpisodeWriter:
    # Writes one episode: structured numeric data to a single HDF5 file, images/point clouds
    # as sidecar files (JPEG/PNG/PCD). Frame index 000000..N-1 aligns state, images and lidar.
    def __init__(self, dataDir, episodeIndex):
        self.dataDir = dataDir
        self.episodeIndex = int(episodeIndex)
        self.dirName = "episode_{:04d}".format(self.episodeIndex)
        self.dir = os.path.join(dataDir, self.dirName)
        self.h5Path = os.path.join(dataDir, self.dirName + ".h5")
        os.makedirs(self.dir, exist_ok=True)

        self.scalars = {}
        self.vectors = {}
        self.labels = {}
        self.frameCount = 0
        self.planDict = None

    def setPlan(self, planDict):
        self.planDict = planDict

    def writePlanFile(self):
        if self.planDict is None:
            return
        with open(os.path.join(self.dir, "plan.json"), "w") as handle:
            json.dump(self.planDict, handle, indent=2)

    def addTime(self, value):
        self.scalars.setdefault("time/t", []).append(float(value))

    def addScalar(self, name, value):
        self.scalars.setdefault(name, []).append(float(value))

    def addVector(self, group, name, value):
        key = "{}/{}".format(group, name)
        self.vectors.setdefault(key, []).append(np.asarray(value, dtype=np.float64).reshape(-1))

    def addLabel(self, name, value):
        self.labels.setdefault(name, []).append(str(value))

    def writeImage(self, camera, kind, index, array, quality=90):
        from PIL import Image

        subdir = os.path.join(self.dir, "images", camera, kind)
        os.makedirs(subdir, exist_ok=True)
        if kind == "rgb":
            path = os.path.join(subdir, "{:06d}.jpg".format(index))
            Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path, format="JPEG", quality=int(quality))
        else:
            path = os.path.join(subdir, "{:06d}.png".format(index))
            Image.fromarray(np.asarray(array, dtype=np.uint16)).save(path, format="PNG")
        return path

    def writeLidar(self, index, points):
        import open3d as o3d

        subdir = os.path.join(self.dir, "lidar")
        os.makedirs(subdir, exist_ok=True)
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        path = os.path.join(subdir, "{:06d}.pcd".format(index))
        o3d.io.write_point_cloud(path, cloud, write_ascii=False, compressed=False)
        return path

    def finalize(self, attrs=None):
        import h5py

        with h5py.File(self.h5Path, "w") as handle:
            for name, values in self.scalars.items():
                handle.create_dataset(name, data=np.array(values, dtype=np.float64))
            for name, values in self.vectors.items():
                handle.create_dataset(name, data=np.array(values, dtype=np.float64))
            for name, values in self.labels.items():
                handle.create_dataset("meta/{}".format(name), data=np.array(values, dtype=h5py.string_dtype()))
            handle.attrs["frameCount"] = int(self.frameCount)
            handle.attrs["episodeIndex"] = int(self.episodeIndex)
            if self.planDict is not None:
                handle.attrs["plan_json"] = json.dumps(self.planDict)
            for key, value in (attrs or {}).items():
                handle.attrs[key] = value
        return self.h5Path