"""Read-only AS2W URDF checks using only the Python standard library."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numbers(element, attribute, count):
    require(element is not None, f"Missing element for {attribute}")
    values = [float(value) for value in element.attrib[attribute].split()]
    require(len(values) == count and all(map(math.isfinite, values)),
            f"Invalid {attribute}: {values}")
    return values


def inspect(path):
    robot = ET.parse(path).getroot()
    require(robot.tag == "robot", "Expected a URDF robot element")
    links = robot.findall("link")
    joints = robot.findall("joint")
    link_names = [link.attrib["name"] for link in links]
    joint_names = [joint.attrib["name"] for joint in joints]
    require(len(set(link_names)) == len(link_names), "Duplicate link names")
    require(len(set(joint_names)) == len(joint_names), "Duplicate joint names")
    kinds = Counter(joint.attrib["type"] for joint in joints)
    require(kinds == {"revolute": 12, "continuous": 4, "fixed": 1},
            f"Unexpected AS2W joint types: {dict(kinds)}")
    expected = {f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR")
                for part in ("hip", "thigh", "calf", "foot")}
    require({j.attrib["name"] for j in joints if j.attrib["type"] != "fixed"} == expected,
            "Unexpected AS2W moving joint names")

    children = set()
    edges = {name: [] for name in link_names}
    joint_report = []
    for joint in joints:
        name, kind = joint.attrib["name"], joint.attrib["type"]
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        require(parent in edges and child in edges, f"{name}: unknown link")
        require(child not in children, f"{child}: multiple parent joints")
        children.add(child)
        edges[parent].append(child)
        entry = {"name": name, "type": kind, "parent": parent, "child": child}
        if kind != "fixed":
            axis = numbers(joint.find("axis"), "xyz", 3)
            require(math.isclose(sum(v * v for v in axis), 1.0, abs_tol=1e-6),
                    f"{name}: axis is not a unit vector")
            limit = joint.find("limit")
            values = {key: numbers(limit, key, 1)[0] for key in ("effort", "velocity")}
            require(all(value > 0 for value in values.values()), f"{name}: invalid limits")
            if kind == "revolute":
                values.update({key: numbers(limit, key, 1)[0] for key in ("lower", "upper")})
                require(values["lower"] < values["upper"], f"{name}: invalid angle range")
            entry.update(axis=axis, urdf_limits=values)
        joint_report.append(entry)
    roots = set(link_names) - children
    require(roots == {"base_link"}, f"Unexpected roots: {sorted(roots)}")
    visited, pending = set(), ["base_link"]
    while pending:
        node = pending.pop()
        require(node not in visited, f"Repeated link in tree: {node}")
        visited.add(node)
        pending.extend(edges[node])
    require(visited == set(link_names), "Disconnected links or a cycle")

    total_mass = 0.0
    for link in links:
        mass = numbers(link.find("inertial/mass"), "value", 1)[0]
        require(mass > 0, f"{link.attrib['name']}: non-positive mass")
        total_mass += mass
        inertia = link.find("inertial/inertia")
        a, b, c, d, e, f = [numbers(inertia, key, 1)[0]
                            for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        determinant = a * b * c + 2 * d * e * f - a * f * f - b * e * e - c * d * d
        require(a > 0 and a * b - d * d > 0 and determinant > 0,
                f"{link.attrib['name']}: inertia is not positive definite")

    meshes = sorted({mesh.attrib["filename"] for mesh in robot.findall(".//mesh")})
    require(bool(meshes), "No mesh references found")
    for name in meshes:
        mesh = (path.parent / name).resolve()
        require(mesh.is_relative_to(path.parent.resolve()), f"Non-local mesh: {name}")
        require(mesh.is_file() and mesh.stat().st_size > 0, f"Missing or empty mesh: {name}")
    return {
        "robot": robot.attrib.get("name"),
        "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "root_link": "base_link",
        "links": len(links),
        "joint_types": dict(kinds),
        "urdf_total_mass_kg": round(total_mass, 6),
        "referenced_mesh_files": len(meshes),
        "joints_in_urdf_order": joint_report,
        "result": "static_checks_passed",
        "limitations": [
            "Mesh contents, scale and collisions have not been verified in a simulator.",
            "URDF mass, inertia and limits are model values, not verified hardware specifications.",
            "URDF order is neither policy action order nor SDK motor index order.",
            "No controller, policy, floating-base simulation or real-robot test is performed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1] / "as2w_model/as2w.urdf")
    args = parser.parse_args()
    try:
        report = inspect(args.urdf.resolve())
    except (ValueError, KeyError, AttributeError, OSError, ET.ParseError) as exc:
        print(f"Model check failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
