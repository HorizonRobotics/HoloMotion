"""Holo G1 asset construction using mjlab's Entity scaffolding.

The caller supplies the committed Holo asset and composed initial pose. No
Unitree default robot, terrain, or policy settings are substituted here.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.entity import EntityCfg
from mjlab.entity.entity import EntityArticulationInfoCfg

from holomotion.src.env.mjlab.components.actuators import native_g1_actuators


def select_g1_asset(asset_path, enabled=False):
    if type(enabled) is not bool:
        raise TypeError('simple collision enabled must be boolean')
    path = Path(asset_path).resolve()
    if enabled:
        path = path.with_name(path.stem + '_simple_collision.xml')
        if not path.is_file():
            raise FileNotFoundError('Primitive collision asset missing: ' + str(path))
    return path


def g1_entity_cfg(asset_path, joint_names, default_joint_pos, root_pos, mesh_dir=None, *, unitree_collision_excludes=False, simple_collision=False, foot_friction_priority=0):
    asset_path = select_g1_asset(asset_path, simple_collision)
    """Build a floating-base entity; terrain is separately owned by Scene.

    Passive XML damping/friction and old force clamps are removed so native
    Unitree position actuators own the motor physics. Body inertials, collisions
    and joint ranges are retained.
    This does not establish equivalence to Isaac's URDF importer.
    """
    if type(unitree_collision_excludes) is not bool:
        raise ValueError('Unitree collision exclusion flag must be boolean')
    if type(foot_friction_priority) is not int or foot_friction_priority < 0:
        raise ValueError('Foot friction priority must be a nonnegative integer')
    asset_path = Path(asset_path).resolve()
    names = tuple(joint_names)
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("Expected 29 unique Holo joint names")
    if set(default_joint_pos) != set(names):
        raise ValueError("Initial pose must specify every Holo joint exactly")
    root = ET.parse(asset_path).getroot()
    actual = [j.get("name") for j in root.findall(".//body/joint")
              if j.get("type") != "free"]
    if set(actual) != set(names):
        raise ValueError("Asset joint names differ from the Holo contract")
    compiler = root.find("compiler")
    compiler.set("meshdir", str(Path(mesh_dir).resolve() if mesh_dir else
                                (asset_path.parent / compiler.get("meshdir", ".")).resolve()))
    # The evaluation MJCF contains a floor; a training Entity must not import it
    # once per environment or bypass the scene's rough terrain.
    for world in root.findall("worldbody"):
        for child in list(world):
            if child.tag != "body":
                world.remove(child)
    for actuator in root.findall("actuator"):
        root.remove(actuator)
    xml = ET.tostring(root, encoding="unicode")

    def spec_fn():
        spec = mujoco.MjSpec.from_string(xml)
        # Match Unitree's foot-over-ground material precedence. With equal
        # priority MuJoCo takes max(foot, ground), suppressing low-friction DR.
        feet = {'left_ankle_roll_link', 'right_ankle_roll_link'}
        matched = set()
        for geom in spec.geoms:
            if geom.parent.name in feet and (geom.contype or geom.conaffinity):
                geom.priority = foot_friction_priority
                matched.add(geom.parent.name)
        if foot_friction_priority and matched != feet:
            raise ValueError('Foot friction priority requires both physical feet')
        if unitree_collision_excludes:
            # Pinned Unitree G1 explicit exclusions; retain all other collisions.
            for body1, body2 in (('left_elbow_link', 'left_wrist_pitch_link'),
                                 ('right_elbow_link', 'right_wrist_pitch_link'),
                                 ('pelvis', 'right_hip_roll_link'), ('pelvis', 'left_hip_roll_link')):
                spec.add_exclude(bodyname1=body1, bodyname2=body2)
        for joint in spec.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            joint.damping[:] = 0.0
            joint.frictionloss = 0.0
            joint.armature = 0.0  # Native actuator configuration owns this.
            # Native actuator forcerange owns the new effort clamp.
            joint.actfrclimited = False
            joint.actfrcrange[:] = 0.0
        return spec

    actuators = native_g1_actuators(names)
    return EntityCfg(
        spec_fn=spec_fn, sort_actuators=True,
        init_state=EntityCfg.InitialStateCfg(pos=tuple(root_pos),
                                             joint_pos=dict(default_joint_pos)),
        articulation=EntityArticulationInfoCfg(actuators=actuators,
                                               soft_joint_pos_limit_factor=0.9),
    )
