"""Check the two supplied X650 descriptions without needing Isaac Lab."""
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ambench_harness.x650.model import (
    ARM_JOINTS, GRIPPER_JOINTS, ROTOR_JOINTS, TILT_JOINTS, WORK_ARM, X650Model,
)


@pytest.mark.parametrize("variant,mass,diagonal", [("tilt", 4.764, .695), ("quad", 4.276, .712)])
def test_description(variant, mass, diagonal):
    model = X650Model(variant)
    assert model.mass == pytest.approx(mass)
    for node in ET.parse(model.path).iter("mesh"):
        assert (model.path.parent / node.get("filename")).is_file()
    assert [model.limits[k].effort for k in ARM_JOINTS] == [4.9, 2.94, 2.94]
    assert set(model.limits) == set(ARM_JOINTS + GRIPPER_JOINTS +
                                    (TILT_JOINTS if variant == "tilt" else ()))
    hubs, thrust = model.rotors()
    assert np.linalg.norm(hubs[0] - hubs[1]) == pytest.approx(diagonal, abs=.0005)
    np.testing.assert_array_equal(model.spin_signs, [1, 1, -1, -1])
    np.testing.assert_array_equal(thrust, [[0, 0, 1]] * 4)
    np.testing.assert_array_equal(np.sign(hubs[:, :2]), [[1, -1], [-1, 1], [1, 1], [-1, -1]])


def test_positive_tilt_about_radial_axis_rotates_hub_and_thrust():
    model = X650Model("tilt")
    hubs, _ = model.rotors()
    moved, thrust = model.rotors([np.pi/4, 0., 0., 0.])
    np.testing.assert_allclose(thrust[0], [-.5, -.5, np.sqrt(.5)], atol=1e-6)
    np.testing.assert_allclose(moved[0] - hubs[0], .06 * (thrust[0] - [0, 0, 1]))
    np.testing.assert_allclose(moved[1:], hubs[1:])


def test_pitch_tcp_optical_frames_and_mimic():
    model = X650Model("quad")
    work = model.fk()
    x = .115 + .24 * np.cos(WORK_ARM[0]) + .204 + .12725
    z = -.0435 + .24 * np.sin(WORK_ARM[0]) + .0099
    np.testing.assert_allclose(work["gripper_tcp_link"][:3, 3], [x, 0., z])
    np.testing.assert_allclose(work["front_camera_optical_link"][:3, 2], [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(work["wrist_camera_optical_link"][:3, 2],
                               [np.cos(.4363323), 0, -np.sin(.4363323)], atol=1e-6)
    assert model.opening(0.) == pytest.approx(.0014)
    assert model.opening(.031) == pytest.approx(.0634)
    opened = model.fk(grip=.031)
    assert opened["gripper_finger_left"][1, 3] == pytest.approx(.031)
    assert opened["gripper_finger_right"][1, 3] == pytest.approx(-.031)
    np.testing.assert_array_equal(work["gripper_tcp_link"], opened["gripper_tcp_link"])
    _, com, inertia = model.inertial()
    _, folded_com, folded_inertia = model.inertial([-2.1817, 2.2340, -.0524])
    assert folded_com[0] < com[0]
    assert folded_inertia[2, 2] < inertia[2, 2]
    assert np.linalg.eigvalsh(inertia).min() > 0.


def test_invalid_configuration():
    with pytest.raises(ValueError):
        X650Model("unknown")
    model = X650Model("quad")
    with pytest.raises(ValueError):
        model.fk(arm=[0, 0, 0, 0])
    with pytest.raises(ValueError):
        model.fk(tilt=np.ones(4))
    with pytest.raises(ValueError):
        model.fk(rotor=[1, 2, 3, np.nan])
    with pytest.raises(ValueError):
        model.opening(.045)


@pytest.mark.parametrize("variant", ["quad", "tilt"])
def test_mujoco_independent_fk_and_composite_inertia(variant):
    mj = pytest.importorskip("mujoco")
    model = X650Model(variant)
    root = ET.parse(model.path).getroot()
    # Preserve fixed frames and body inertias. Render meshes are unnecessary here.
    root.find("mujoco/compiler").set("fusestatic", "false")
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    ET.SubElement(root, "link", name="world")
    floating = ET.SubElement(root, "joint", name="floating_root", type="floating")
    ET.SubElement(floating, "parent", link="world")
    ET.SubElement(floating, "child", link="base_link")
    plant = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(plant)
    arm = np.deg2rad([10., 25., 15.])
    tilt = [.1, -.2, .4, -.2] if variant == "tilt" else None
    rotor = [.12, -.5, .8, .4]
    for names, angles in ((ARM_JOINTS, arm), (GRIPPER_JOINTS, [.01, .01]),
                          (TILT_JOINTS, tilt), (ROTOR_JOINTS, rotor)):
        if angles is not None:
            for name, angle in zip(names, angles):
                data.joint(name).qpos[0] = angle
    mj.mj_forward(plant, data)
    for name, pose in model.fk(arm, .01, tilt, rotor).items():
        np.testing.assert_allclose(pose[:3, 3], data.body(name).xpos, atol=1e-8)
        np.testing.assert_allclose(pose[:3, :3], data.body(name).xmat.reshape(3, 3), atol=1e-8)
    mass, com, inertia = model.inertial(arm, .01, tilt, rotor)
    assert mass == pytest.approx(plant.body_mass.sum())
    np.testing.assert_allclose(com, data.subtree_com[0], atol=1e-8)
    xx, yy, zz, xy, xz, yz = data.cinert.sum(axis=0)[:6]
    np.testing.assert_allclose(inertia, [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], atol=1e-8)
