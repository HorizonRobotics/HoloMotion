"""A bounded clock schedule for gradually introducing training variation."""

import math


def curriculum_strength(
    elapsed_seconds, *, warmup_seconds=5400.0, ramp_seconds=1800.0
):
    """Return 0 during warmup and linearly increase to 1 over the ramp."""
    if not all(
        math.isfinite(v)
        for v in (elapsed_seconds, warmup_seconds, ramp_seconds)
    ):
        raise ValueError("Curriculum times must be finite")
    if elapsed_seconds < 0 or warmup_seconds < 0 or ramp_seconds <= 0:
        raise ValueError("Invalid curriculum times")
    return min(
        1.0, max(0.0, (elapsed_seconds - warmup_seconds) / ramp_seconds)
    )


def build_hybrid_model(robot_urdf, output, *, self_collisions=True):
    """Build both actuator types into one model; evaluation keeps its own model."""
    from pathlib import Path
    import xml.etree.ElementTree as ET

    import mujoco

    from holomotion.src.env.reference_tracking.model import build_model
    from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES

    output = Path(output)
    build_model(
        robot_urdf,
        output.with_name("curriculum_legacy.xml"),
        self_collisions=self_collisions,
        actuator_model="implicit_pd",
    )
    build_model(
        robot_urdf,
        output.with_name("curriculum_unitree.xml"),
        self_collisions=self_collisions,
        actuator_model="unitree",
    )
    root = ET.parse(output.with_name("curriculum_legacy.xml")).getroot()
    unitree = ET.parse(output.with_name("curriculum_unitree.xml")).getroot()
    actuators = root.find("actuator")
    for motor in unitree.find("actuator"):
        motor.attrib["name"] += "_curriculum_unitree"
        actuators.append(motor)
    custom = root.find("custom")
    if custom is None:
        custom = ET.SubElement(root, "custom")
    ET.SubElement(custom, "numeric", name="unitree_actuator_v1", data="1")
    ET.SubElement(custom, "numeric", name="curriculum_actuator_v1", data="1")
    ET.indent(root)
    output.write_text(ET.tostring(root, encoding="unicode"))
    model = mujoco.MjModel.from_xml_path(str(output))
    if (model.nq, model.nv, model.nu) != (36, 35, 58):
        raise ValueError("Unexpected curriculum model dimensions")
    if [model.joint(i).name for i in range(1, model.njnt)] != G1_JOINT_NAMES:
        raise ValueError("Unexpected curriculum joint order")
    return model
