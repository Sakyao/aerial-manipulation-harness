"""Stream a third-person camera to H.264 with simulation-time frame timing."""
import numpy as np


class OverviewVideo:
    def __init__(self, camera, path, physics_dt, fps=15, *, async_encode=False):
        import imageio_ffmpeg
        self.camera = camera
        self.path = path
        self.stride = max(1,round(1/(physics_dt*fps)))
        self.frames = 0
        self.last_step = -1
        width, height = camera.cfg.width, camera.cfg.height
        self.writer = imageio_ffmpeg.write_frames(str(path),(width,height),fps=1/(physics_dt*self.stride),
                        codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',
                        quality=7,output_params=['-threads','2','-movflags','+faststart'])
        self.async_encode = async_encode
        if async_encode:
            from ambench_harness.async_video import AsyncVideoWriter
            self.writer = AsyncVideoWriter(self.writer)
        else:
            self.writer.send(None)

    def capture(self,step,force=False):
        if step == self.last_step or (not force and step % self.stride):
            return
        from .robot_io import array
        self.camera.update(0.,force_recompute=True)
        rgb=np.ascontiguousarray(array(self.camera.data.output['rgb'])[0,...,:3],dtype=np.uint8)
        if self.frames==0:
            from PIL import Image
            Image.fromarray(rgb).save(self.path.with_suffix('.first_frame.png'))
        self.writer.send(rgb)
        self.last_step=step
        self.frames+=1

    def close(self):
        self.writer.close()
        if self.async_encode and (self.writer.frames != self.frames or
                                  not self.path.is_file() or not self.path.stat().st_size):
            raise RuntimeError(f"Incomplete recording: {self.path}")


def copy_scene_perspective(stage, scene_path, destination):
    """Keep original world pose and optics, inside the robot render partition."""
    from pxr import Usd, UsdGeom
    source_stage=Usd.Stage.Open(str(scene_path))
    source=UsdGeom.Camera(source_stage.GetPrimAtPath('/World/Camera_Perspective'))
    if not source:
        raise ValueError(f'Missing Camera_Perspective in {scene_path}')
    camera=UsdGeom.Camera.Define(stage,destination)
    for attr in source.GetPrim().GetAttributes():
        # Do not author new-schema fallback exposure inputs: doing so enables
        # physical exposure in RTX and overexposes legacy cameras.
        if attr.GetName().startswith('xformOp') or not attr.HasAuthoredValueOpinion():
            continue
        value=attr.Get()
        if value is not None:
            camera.GetPrim().CreateAttribute(attr.GetName(),attr.GetTypeName(),custom=attr.IsCustom()).Set(value)
    matrix=UsdGeom.Xformable(source).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    camera.AddTransformOp().Set(matrix)
    return dict(source_prim='/World/Camera_Perspective',render_prim=destination,
                world_transform=[list(row) for row in matrix],
                focal_length=float(source.GetFocalLengthAttr().Get()),
                horizontal_aperture=float(source.GetHorizontalApertureAttr().Get()),
                vertical_aperture=float(source.GetVerticalApertureAttr().Get()))
