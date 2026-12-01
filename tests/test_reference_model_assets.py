"""Model identity and standalone exports must survive dataset relocation."""

import hashlib
import xml.etree.ElementTree as ET

import mujoco
import pytest

from holomotion.src.env.reference_tracking.model import build_model
from holomotion.src.env.reference_tracking.robot import G1_JOINT_NAMES


MESH = (
    b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
)


def robot_asset(directory):
    directory.mkdir(parents=True)
    (directory / "mesh.obj").write_bytes(MESH)
    root = ET.Element("robot", name="asset_relocation_fixture")
    parent = "pelvis"
    for index in range(30):
        name = "pelvis" if index == 0 else f"link_{index}"
        link = ET.SubElement(root, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "mass", value="1")
        ET.SubElement(
            inertial,
            "inertia",
            ixx=".01",
            iyy=".01",
            izz=".01",
            ixy="0",
            ixz="0",
            iyz="0",
        )
        if index == 0:
            geometry = ET.SubElement(ET.SubElement(link, "visual"), "geometry")
            ET.SubElement(
                geometry, "mesh", filename="mesh.obj", scale=".05 .05 .05"
            )
        if index:
            joint = ET.SubElement(
                root, "joint", name=G1_JOINT_NAMES[index - 1], type="revolute"
            )
            ET.SubElement(joint, "parent", link=parent)
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz="0 0 .1")
            ET.SubElement(joint, "axis", xyz="0 1 0")
            ET.SubElement(
                joint,
                "limit",
                lower="-1",
                upper="1",
                velocity="10",
                effort="100",
            )
        parent = name
    path = directory / "robot.urdf"
    path.write_text(ET.tostring(root, encoding="unicode"))
    return path


def digest(model):
    return hashlib.sha256(model.__getstate__()).hexdigest()


def test_model_hash_is_independent_of_input_and_output_directories(tmp_path):
    models = []
    for label in ("first", "different/second"):
        source = robot_asset(tmp_path / label / "input")
        models.append(build_model(source, tmp_path / label / "output/g1.xml"))
    assert digest(models[0]) == digest(models[1])
    assert b"model_assets/mesh.obj" in bytes(models[0].paths)
    assert str(tmp_path).encode() not in bytes(models[0].paths)


def test_export_reopens_after_source_assets_move(tmp_path):
    source = robot_asset(tmp_path / "input")
    before = {p.name: p.read_bytes() for p in source.parent.iterdir()}
    output = tmp_path / "output/g1.xml"
    model = build_model(source, output)
    assert before == {p.name: p.read_bytes() for p in source.parent.iterdir()}
    source.parent.rename(tmp_path / "moved_input")
    assert digest(mujoco.MjModel.from_xml_path(str(output))) == digest(model)


def test_different_meshes_with_the_same_basename_are_rejected(tmp_path):
    source = robot_asset(tmp_path / "input")
    other = source.parent / "other/mesh.obj"
    other.parent.mkdir()
    other.write_bytes(MESH + b"# different source\n")
    tree = ET.parse(source)
    visual = ET.SubElement(tree.getroot().find("link"), "visual")
    ET.SubElement(
        ET.SubElement(visual, "geometry"), "mesh", filename="other/mesh.obj"
    )
    tree.write(source)
    with pytest.raises(ValueError, match="Conflicting robot mesh basename"):
        build_model(source, tmp_path / "output/g1.xml")


def test_conflicting_export_asset_is_preserved_and_rejected(tmp_path):
    source = robot_asset(tmp_path / "input")
    destination = tmp_path / "output/model_assets/mesh.obj"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"existing unrelated bytes")
    with pytest.raises(ValueError, match="Existing robot mesh differs"):
        build_model(source, destination.parent.parent / "g1.xml")
    assert destination.read_bytes() == b"existing unrelated bytes"
