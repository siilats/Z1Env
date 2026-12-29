"""Assemble the Drake Z1 button-press scene and configure its Meshcat view."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pydrake.all import (
    AddCompliantHydroelasticProperties, AddContactMaterial,
    AddMultibodyPlantSceneGraph, Box, CoulombFriction, DiagramBuilder,
    Diagram, GeometryId, MeshcatVisualizer, MeshcatVisualizerParams, MultibodyPlant,
    Parser, ProximityProperties, RigidTransform, RollPitchYaw, RotationMatrix,
    PrismaticJoint, RevoluteJoint, RigidBody,
)


DT = .002
NAMES = tuple(f"joint{i}" for i in range(1, 7))
ROBOT = Path(__file__).resolve().parents[1] / "Z1Env" / "robots"


@dataclass(frozen=True)
class Fixture:
    gap: float
    stiffness: float
    trip: float
    yaw: float


FIXTURES = {
    "nominal": Fixture(.035, 900., .0025, 0.),
    "offset-stiff": Fixture(.053, 1100., .0035, .10),
    "near-soft": Fixture(.022, 650., .0035, -.08),
}


@dataclass(frozen=True)
class ButtonScene:
    diagram: Diagram
    plant: MultibodyPlant
    joints: list[RevoluteJoint]
    active: list[RevoluteJoint]
    gripper: RevoluteJoint
    tip: RigidBody
    slider: PrismaticJoint
    probe: GeometryId
    cap: GeometryId
    fixture_geometry: set[GeometryId]
    probe_offset: np.ndarray
    initial_pose: RigidTransform
    start: np.ndarray
    alignment: np.ndarray
    center: np.ndarray
    axis: np.ndarray
    visualizer: MeshcatVisualizer | None


def add_arm(parser):
    root = ET.parse(ROBOT / "z1.urdf").getroot()
    for link in root.findall("link"):
        visual = link.find("visual/geometry/mesh")
        for collision in link.findall("collision/geometry/mesh"):
            # Drake needs a supported format to construct the contact convex hull.
            if visual is not None and collision.attrib["filename"].lower().endswith(".stl"):
                collision.set("filename", visual.attrib["filename"])
    return parser.AddModelsFromString(ET.tostring(root, encoding="unicode"), "urdf")[0]


def add_button_world(parser, center, rotation, stiffness):
    world = ET.parse(ROBOT / "button_press_world.sdf").getroot()
    model = world.find("world/model")
    pose = np.r_[center, RollPitchYaw(rotation).vector()]
    model.find("pose").text = " ".join(str(value) for value in pose)
    model.find("joint[@name='plunger_travel']/axis/dynamics/spring_stiffness").text = str(stiffness)
    ET.register_namespace("drake", "http://drake.mit.edu")
    return parser.AddModelsFromString(ET.tostring(world, encoding="unicode"), "sdf")[0]


def build_scene(spec, meshcat=None, *, joint_pair=None):
    builder = DiagramBuilder()
    plant, scene = AddMultibodyPlantSceneGraph(builder, DT / 2)
    parser = Parser(plant)
    parser.package_map().Add("robots", str(ROBOT))
    arm = add_arm(parser)
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("link0", arm))
    joints = [plant.GetJointByName(name, arm) for name in NAMES]
    active = joints if joint_pair is None else [joints[i] for i in joint_pair]
    two_joints = joint_pair is not None
    for joint in active:
        plant.AddJointActuator(joint.name(), joint, 20.)
    # Set the gripper position once and keep it fixed during the rollout.
    gripper = plant.GetJointByName("jointGripper", arm)
    angles = [.025, .51 - spec.gap / .37, -1.9, 1.39, 0., 0.] if two_joints else [0., 1.1, -1.9, .8, 0., 0.]
    if joint_pair == (1, 2):
        angles[0] = 0.
    for joint, angle in zip(joints, angles):
        joint.set_default_angle(angle)

    tip = plant.GetBodyByName("tcp_link", arm)
    # The gripper nose projects 10 mm past the URDF TCP. The pad sits on
    # the fixed jaw, with its outer face 3 mm beyond the nose.
    nose = np.array([.010, 0., -.010])
    thickness = .003
    probe_offset = nose + np.array([thickness, 0., 0.])
    pad_pose = RigidTransform(nose + np.array([thickness / 2, 0., 0.]))
    pad = Box(thickness, .012, .012)
    rubber = ProximityProperties()
    AddCompliantHydroelasticProperties(.001, 2e6, rubber)
    AddContactMaterial(rubber, dissipation=2., friction=CoulombFriction(.85, .70))
    probe = plant.RegisterCollisionGeometry(tip, pad_pose, pad, "rubber pad", rubber)
    plant.RegisterVisualGeometry(tip, pad_pose, pad, "rubber pad", [.14, .14, .17, 1.])

    # The nominal tool position for the fixed starting joint configuration
    # comes from a separate kinematic plant (the simulation plant is not finalized yet).
    kin = MultibodyPlant(DT / 2)
    kp = Parser(kin)
    kp.package_map().Add("robots", str(ROBOT))
    ka = add_arm(kp)
    kin.WeldFrames(kin.world_frame(), kin.GetFrameByName("link0", ka))
    kin.Finalize()
    kc = kin.CreateDefaultContext()
    for joint in joints:
        kin.GetJointByName(joint.name(), ka).set_angle(kc, joint.get_default_angle())
    initial_pose = kin.EvalBodyPoseInWorld(kc, kin.GetBodyByName("tcp_link", ka))
    start = initial_pose @ probe_offset
    R = RotationMatrix.MakeZRotation(0. if two_joints else spec.yaw)
    axis = R.matrix()[:, 0]
    alignment = start
    if two_joints:
        # At this shoulder angle, J2 moves the tool horizontally to first order.
        kin.GetJointByName("joint1", ka).set_angle(kc, 0.)
        kin.GetJointByName("joint2", ka).set_angle(kc, .51)
        alignment = kin.EvalBodyPoseInWorld(kc, kin.GetBodyByName("tcp_link", ka)) @ probe_offset
        alignment = alignment + .025 * axis
        center = alignment + (.002 + .004) * axis
    else:
        center = start + (spec.gap + .004) * axis
    fixture = add_button_world(parser, center, R, spec.stiffness)
    button = plant.GetBodyByName("plunger", fixture)
    slider = plant.GetJointByName("plunger_travel", fixture)
    (cap,) = plant.GetCollisionGeometriesForBody(button)
    housing = plant.GetBodyByName("housing", fixture)
    fixture_geometry = set(plant.GetCollisionGeometriesForBody(housing))
    plant.set_penetration_allowance(.0005)
    plant.Finalize()

    visualizer = None
    if meshcat is not None:
        if two_joints:
            meshcat.SetCameraPose(center + np.array([-.11, -.27, .11]),
                                  center + np.array([-.018, 0., 0.]))
        visualizer = MeshcatVisualizer.AddToBuilder(
            builder, scene, meshcat, MeshcatVisualizerParams(publish_period=.02))
        visualizer.StartRecording()
    return ButtonScene(
        diagram=builder.Build(), plant=plant, joints=joints, active=active,
        gripper=gripper, tip=tip, slider=slider, probe=probe, cap=cap,
        fixture_geometry=fixture_geometry, probe_offset=probe_offset,
        initial_pose=initial_pose, start=start, alignment=alignment,
        center=center, axis=axis, visualizer=visualizer,
    )
