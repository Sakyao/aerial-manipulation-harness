"""Calibrated synthetic wrist-depth fixtures."""
import numpy as np
from scipy.spatial.transform import Rotation


def render(model, shape, center, *, radii=(.033, .024, .025), yaw=0., radius=.020):
    focal = 384*19.6/20.955
    k = np.array([[focal, 0., 192.], [0., focal, 192.], [0., 0., 1.]])
    fk = model.fk(grip=.031)
    pose = np.linalg.inv(fk["gripper_tcp_link"]) @ fk["wrist_camera_optical_link"]
    y, x = np.indices((384, 384))
    rays = np.stack([x, y, np.ones_like(x)], axis=2) @ np.linalg.inv(k).T @ pose[:3, :3].T
    origin = pose[:3, 3]-center
    direction = rays
    if shape == "lamp":
        # A known spherical cap and a rectangular body. Pad contact faces
        # cannot be seen in the frontal view.
        half = np.array([.021, .022, .021])
        near, far = (-half-origin)/rays, (half-origin)/rays
        front, back = np.minimum(near, far).max(axis=2), np.maximum(near, far).min(axis=2)
        housing = np.where(front <= back, front, np.inf)
        origin = (origin + [.024, 0., 0.])/.019
        direction = rays/.019
    elif shape == "fruit":
        axes = Rotation.from_euler("z", yaw).as_matrix()
        origin = origin @ axes/radii
        direction = rays @ axes/radii
    else:
        origin = origin[:2]/radius
        direction = rays[:, :, :2]/radius
    a = np.sum(direction*direction, axis=2)
    b = direction @ origin
    disc = b*b-a*(origin @ origin-1.)
    hit = (-b-np.sqrt(np.maximum(0., disc)))/a
    mask = (disc > 0.) & (hit > 0.)
    if shape == "lamp":
        hit = np.minimum(housing, np.where(mask, hit, np.inf))
        mask = np.isfinite(hit)
    if shape == "can":
        mask &= abs(pose[2, 3]+hit*rays[:, :, 2]-center[2]) < .032
    depth = np.where(mask, hit, (.73-pose[0, 3])/rays[:, :, 0])
    return dict(depth=depth, mask=mask, K=k, camera_to_world=pose)
