"""Read the assembled SO-101 follower and compute its base-relative gripper pose."""

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import serial


MODEL = Path(__file__).with_name("so101_new_calib.urdf")
CALIBRATION = (
    Path.home() / ".cache/huggingface/lerobot/calibration/robots"
    / "so_follower/so101_follower_01.json"
)
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def checksum(payload):
    return (~sum(payload)) & 0xff


def read_register(port, motor_id, address, size):
    payload = bytes((motor_id, 4, 2, address, size))
    port.reset_input_buffer()
    port.write(b"\xff\xff" + payload + bytes((checksum(payload),)))
    reply = port.read(size + 6)
    if (
        len(reply) != size + 6
        or reply[:4] != bytes((255, 255, motor_id, size + 2))
        or reply[-1] != checksum(reply[2:-1])
        or reply[4] != 0
    ):
        raise RuntimeError(f"Invalid response from servo {motor_id}: {reply.hex(' ')}")
    return int.from_bytes(reply[5:-1], "little")


def read_angles(port_name, calibration):
    counts, angles, out_of_range = {}, {}, []
    with serial.Serial(port_name, 1_000_000, timeout=0.2) as port:
        time.sleep(0.1)
        for name in ARM_JOINTS:
            joint = calibration[name]
            motor_id = joint["id"]
            lo = read_register(port, motor_id, 9, 2)
            hi = read_register(port, motor_id, 11, 2)
            offset = read_register(port, motor_id, 31, 2)
            if offset & 2048:
                offset = -(offset & 2047)
            if (lo, hi, offset) != (
                joint["range_min"], joint["range_max"], joint["homing_offset"]
            ):
                raise RuntimeError(f"{name} servo calibration differs from the saved profile")
            position = read_register(port, motor_id, 56, 2)
            if position & 32768:
                position = -(position & 32767)
            if not lo <= position <= hi:
                out_of_range.append(name)
            counts[name] = position
            # Match the installed LeRobot DEGREES normalization.
            angles[name] = (position - (lo + hi) / 2) * 360 / 4095
    return counts, angles, out_of_range


def transform(xyz, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = xyz
    return matrix


def axis_rotation(axis, angle):
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def gripper_pose(model, angles):
    joints_by_child = {j.find("child").get("link"): j for j in model.findall("joint")}
    chain = []
    child = "gripper_frame_link"
    while child != "base_link":
        joint = joints_by_child[child]
        chain.append(joint)
        child = joint.find("parent").get("link")

    pose = np.eye(4)
    for joint in reversed(chain):
        origin = joint.find("origin")
        xyz = [float(value) for value in origin.get("xyz", "0 0 0").split()]
        roll, pitch, yaw = map(float, origin.get("rpy", "0 0 0").split())
        rotation = (
            axis_rotation((0, 0, 1), yaw)
            @ axis_rotation((0, 1, 0), pitch)
            @ axis_rotation((1, 0, 0), roll)
        )
        pose = pose @ transform(xyz, rotation)
        if joint.get("type") != "fixed":
            axis = [float(value) for value in joint.find("axis").get("xyz").split()]
            angle = np.deg2rad(angles[joint.get("name")])
            pose = pose @ transform((0, 0, 0), axis_rotation(axis, angle))
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    args = parser.parse_args()
    counts, angles, out_of_range = read_angles(
        args.port, json.loads(args.calibration.read_text(encoding="utf-8"))
    )
    pose = gripper_pose(ET.parse(MODEL).getroot(), angles)
    print(json.dumps({
        "encoder_counts": counts,
        "joint_degrees": angles,
        "outside_calibrated_range": out_of_range,
        "gripper_xyz_m": pose[:3, 3].tolist(),
        "gripper_rotation": pose[:3, :3].tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
