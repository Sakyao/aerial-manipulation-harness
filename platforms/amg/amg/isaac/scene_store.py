import glob
import os


class SceneStore:
    # Minimal lookup for pre-generated scene USDs (scene_XXXX.usd) in a directory. Used to pick
    # one environment per run without depending on any generation package.
    prefix = "scene_"
    suffix = ".usd"

    @classmethod
    def scenePaths(cls, scenesDir):
        pattern = os.path.join(scenesDir, "**", cls.prefix + "*" + cls.suffix)
        return sorted(glob.glob(pattern, recursive=True))

    @classmethod
    def availablePaths(cls, scenesDir):
        if not scenesDir:
            return []
        return [path for path in cls.scenePaths(scenesDir) if os.path.getsize(path) > 0]

    @classmethod
    def selectPath(cls, scenesDir, index):
        paths = cls.availablePaths(scenesDir)
        if not paths:
            return None
        return paths[int(index) % len(paths)]