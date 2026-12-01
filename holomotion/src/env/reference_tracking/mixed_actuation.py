"""One batched physics model for separate implicit-PD and Unitree worlds.

Even world IDs use implicit PD, odd world IDs use Unitree. The two-element
batched model arrays are indexed by world ID modulo two in MuJoCo Warp.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from .robot import G1_JOINT_NAMES


def is_mixed_model(model):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, 'curriculum_actuator_v1') >= 0


def build_mixed_model(robot_urdf, output, *, self_collisions=True):
    """Build the existing, independently qualified two-actuator topology."""
    from .model import build_model

    output = Path(output)
    legacy_path = output.with_name('curriculum_legacy.xml')
    unitree_path = output.with_name('curriculum_unitree.xml')
    build_model(robot_urdf, legacy_path, self_collisions=self_collisions, actuator_model='implicit_pd')
    build_model(robot_urdf, unitree_path, self_collisions=self_collisions, actuator_model='unitree')
    root = ET.parse(legacy_path).getroot()
    unitree = ET.parse(unitree_path).getroot()
    # The two original models must share inertial parameters. Avoid silently
    # changing either physical plant if a future robot configuration diverges.
    legacy_mj = mujoco.MjModel.from_xml_path(str(legacy_path))
    unitree_mj = mujoco.MjModel.from_xml_path(str(unitree_path))
    import numpy as np
    if not np.array_equal(legacy_mj.dof_armature, unitree_mj.dof_armature):
        raise ValueError('Mixed actuator models have different armature; qualify per-world inertia first')
    actuators = root.find('actuator')
    for motor in unitree.find('actuator'):
        motor.attrib['name'] += '_curriculum_unitree'
        actuators.append(motor)
    custom = root.find('custom')
    if custom is None:
        custom = ET.SubElement(root, 'custom')
    ET.SubElement(custom, 'numeric', name='unitree_actuator_v1', data='1')
    ET.SubElement(custom, 'numeric', name='curriculum_actuator_v1', data='1')
    ET.indent(root)
    output.write_text(ET.tostring(root, encoding='unicode'))
    model = mujoco.MjModel.from_xml_path(str(output))
    if (model.nq, model.nv, model.nu) != (36, 35, 58):
        raise ValueError('Unexpected mixed actuator model dimensions')
    if [model.joint(i).name for i in range(1, model.njnt)] != G1_JOINT_NAMES:
        raise ValueError('Unexpected mixed actuator joint order')
    return model
