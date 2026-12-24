import xml.etree.ElementTree as ET
from pathlib import Path

from stretch_mujoco import utils


def test_insert_include_keeps_windows_path_literal():
    path = r"C:\Users\new\robot\stretch_temp_abs.xml"
    xml = utils.insert_line_after_mujoco_tag(
        '<mujoco model="base"><worldbody/></mujoco>', f'<include file="{path}"/>'
    )
    root = ET.fromstring(xml)
    assert root[0].tag == "include"
    assert root[0].get("file") == path
    assert root[1].tag == "worldbody"


def test_absolute_assets_are_expanded_once(tmp_path, monkeypatch):
    models = tmp_path / "robot models"
    models.mkdir()
    source = models / "stretch.xml"
    source.write_text(
        '<mujoco><compiler assetdir="assets"/><asset>'
        '<mesh name="hand.stl" file="hand.stl"/><mesh file="left_hand.stl"/>'
        '<mesh name="other" file="hand.stl"/></asset></mujoco>'
    )
    monkeypatch.setattr(utils, "models_path", str(models))
    monkeypatch.setattr(utils, "default_robot_xml_path", str(source))

    root = ET.parse(utils.get_absolute_path_stretch_xml()).getroot()
    assert Path(root.find("compiler").get("assetdir")) == models / "assets"
    meshes = root.findall("asset/mesh")
    assert meshes[0].get("name") == "hand.stl"
    assert [Path(mesh.get("file")) for mesh in meshes] == [
        models / "assets" / name for name in ("hand.stl", "left_hand.stl", "hand.stl")
    ]
