"""Run Z1 button contact in Drake and export the measured forces and motor torques."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pydrake.all import (
    AddCompliantHydroelasticProperties, AddContactMaterial, AddRigidHydroelasticProperties,
    AddMultibodyPlantSceneGraph, Box, CoulombFriction, Cylinder, DiagramBuilder, FixedOffsetFrame,
    JacobianWrtVariable, LinearSpringDamper, Meshcat, MeshcatVisualizer, MeshcatVisualizerParams, MultibodyPlant,
    Parser, PrismaticJoint, ProximityProperties, RigidTransform, RotationMatrix,
    Simulator, SpatialInertia, UnitInertia,
)
from scipy.spatial.transform import Rotation

from button_force_control import ButtonController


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


def add_arm(parser):
    root = ET.parse(ROBOT / "z1.urdf").getroot()
    for link in root.findall("link"):
        visual = link.find("visual/geometry/mesh")
        for collision in link.findall("collision/geometry/mesh"):
            # Drake needs a supported format to construct the contact convex hull.
            if visual is not None and collision.attrib["filename"].lower().endswith(".stl"):
                collision.set("filename", visual.attrib["filename"])
    return parser.AddModelsFromString(ET.tostring(root, encoding="unicode"), "urdf")[0]


def simulate(spec, meshcat=None, *, joint_pair=None):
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
    frame = plant.AddFrame(FixedOffsetFrame("fixture", plant.world_frame(), RigidTransform(R, center)))
    button = plant.AddRigidBody(
        "plunger", plant.AddModelInstance("button"),
        SpatialInertia(.025, np.zeros(3), UnitInertia.SolidCylinder(.011, .008, [1., 0., 0.])),
    )
    slider = plant.AddJoint(PrismaticJoint("plunger_travel", frame, button.body_frame(),
                                           [1., 0., 0.], 0., .009, 1.5))
    cap_shape = Cylinder(.011, .008)
    cap_pose = RigidTransform(RotationMatrix.MakeYRotation(np.pi / 2))
    plastic = ProximityProperties()
    AddRigidHydroelasticProperties(.003, plastic)
    AddContactMaterial(plastic, dissipation=.2, friction=CoulombFriction(.6, .5))
    cap = plant.RegisterCollisionGeometry(button, cap_pose, cap_shape, "cap", plastic)
    plant.RegisterVisualGeometry(button, cap_pose, cap_shape, "cap", [.78, .12, .12, 1.])
    bezel_pose = RigidTransform(R @ cap_pose.rotation(), center + .046 * axis)
    bezel = Cylinder(.016, .032)
    housing = plant.RegisterCollisionGeometry(plant.world_body(), bezel_pose, bezel, "bezel", plastic)
    plant.RegisterVisualGeometry(plant.world_body(), bezel_pose, bezel, "bezel", [.32, .36, .40, 1.])
    # Build the front collar as an open sleeve around the sliding red cap.
    # It joins the rear housing without obscuring the cap during its stroke.
    fixture_geometry = {housing}
    for i in range(24):
        angle = 2 * np.pi * i / 24
        ring_rotation = RotationMatrix.MakeXRotation(angle)
        offset = ring_rotation @ np.array([.017, .0146, 0.])
        ring_pose = RigidTransform(R @ ring_rotation, center + R @ offset)
        shape = Box(.029, .0032, .004)
        name = f"collar_{i}"
        fixture_geometry.add(plant.RegisterCollisionGeometry(
            plant.world_body(), ring_pose, shape, name, plastic))
        plant.RegisterVisualGeometry(plant.world_body(), ring_pose, shape, name,
                                     [.32, .36, .40, 1.])
    plant.AddForceElement(LinearSpringDamper(
        plant.world_body(), center - .06 * axis, button, np.zeros(3),
        .06, spec.stiffness, 0.,
    ))
    plant.set_penetration_allowance(.0005)
    plant.Finalize()

    if meshcat is not None:
        if two_joints:
            meshcat.SetCameraPose(center + np.array([-.11, -.27, .11]),
                                  center + np.array([-.018, 0., 0.]))
        visualizer = MeshcatVisualizer.AddToBuilder(
            builder, scene, meshcat, MeshcatVisualizerParams(publish_period=.02))
        visualizer.StartRecording()
    diagram = builder.Build()
    simulator = Simulator(diagram)
    context = plant.GetMyMutableContextFromRoot(simulator.get_mutable_context())
    gripper.Lock(context)
    if two_joints:
        for index, joint in enumerate(joints):
            if index not in joint_pair:
                joint.Lock(context)
    indices = [joint.velocity_start() for joint in active]
    motor_slots = [plant.GetJointActuatorByName(joint.name(), arm).input_start()
                   for joint in active]
    command = plant.get_actuation_input_port().FixValue(context, np.zeros(len(active)))
    simulator.Initialize()
    controller = ButtonController(alignment, axis, np.full(len(active), 20.))
    if two_joints:
        controller.phase = "align"
        controller.alignment_start = start
    reference_rotation = initial_pose.rotation().matrix()
    rows = []
    unintended_contact = False
    aligned = False
    for tick in range(round((9. if two_joints else 7.) / DT)):
        x = plant.EvalBodyPoseInWorld(context, tip)
        error = Rotation.from_matrix(reference_rotation @ x.rotation().matrix().T).as_rotvec()
        world = plant.world_frame()
        J = plant.CalcJacobianSpatialVelocity(
            context, JacobianWrtVariable.kV, tip.body_frame(), probe_offset, world, world
        )[:, indices]
        if two_joints:
            J[:3] = 0.  # Locked wrist orientation cannot track a separate target.
        contacts = plant.get_contact_results_output_port().Eval(context)
        button_force = np.zeros(3)
        for i in range(contacts.num_hydroelastic_contacts()):
            info = contacts.hydroelastic_contact_info(i)
            surface = info.contact_surface()
            pair = {surface.id_M(), surface.id_N()}
            if pair == {probe, cap}:
                force = info.F_Ac_W().translational()
                button_force += force if surface.id_M() == cap else -force
            elif cap in pair or fixture_geometry.intersection(pair):
                unintended_contact = True
        for i in range(contacts.num_point_pair_contacts()):
            pair = contacts.point_pair_contact_info(i).point_pair()
            if cap in (pair.id_A, pair.id_B) or fixture_geometry.intersection((pair.id_A, pair.id_B)):
                unintended_contact = True
        normal = axis @ button_force
        shear = np.linalg.norm(button_force - normal * axis)
        travel = slider.get_translation(context)
        velocity = plant.GetVelocities(context)[indices]
        gravity = -plant.CalcGravityGeneralizedForces(context)[indices]
        tau = controller.step(DT, x @ probe_offset, error, J, velocity, gravity,
                              max(0., normal), travel >= spec.trip)
        effort = np.empty(len(active))
        effort[motor_slots] = tau
        command.GetMutableData().get_mutable_value().SetFromVector(effort)
        aligned |= two_joints and controller.phase != "align"
        gap = axis @ (center - .004 * axis - (x @ probe_offset))
        rows.append(np.r_[tick * DT, travel, normal, tau, (x @ probe_offset)[2], shear, gap, aligned,
                          controller.phase == "press", travel >= spec.trip])
        simulator.AdvanceTo((tick + 1) * DT)
    if meshcat is not None:
        visualizer.StopRecording()
        visualizer.PublishRecording()
    result = np.asarray(rows)
    passed = (controller.pressed and result[-1, 1] < .001
              and result[:, 2].max() <= 12. and not unintended_contact)
    return result, passed, unintended_contact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("z1-button-results"))
    parser.add_argument("--meshcat", action="store_true", help="Export offline 3D replays")
    parser.add_argument("--two-joints", action="store_true", help="Drive J1 and J2, lock J3 through J6")
    parser.add_argument("--joint-pair", choices=("j1-j2", "j2-j3"))
    args = parser.parse_args()
    pair = (1, 2) if args.joint_pair == "j2-j3" else (
        (0, 1) if args.two_joints or args.joint_pair else None)
    names = NAMES if pair is None else tuple(NAMES[i] for i in pair)
    args.output.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, len(FIXTURES), figsize=(12, 7), sharex="col")
    success = True
    for col, (name, fixture) in enumerate(FIXTURES.items()):
        meshcat = Meshcat() if args.meshcat else None
        data, passed, unwanted = simulate(fixture, meshcat, joint_pair=pair)
        if meshcat is not None:
            (args.output / f"{name}.html").write_text(meshcat.StaticHtml(), encoding="utf-8")
        np.savetxt(args.output / f"{name}.csv", data, delimiter=",", comments="",
                   header="time_s,travel_m,force_n," + ",".join(f"{n}_nm" for n in names)
                   + ",tool_z_m,shear_force_n,nominal_gap_m,aligned,press_phase,switch_in")
        t, travel, force = data[:, :3].T
        axes[0, col].set_title(f"{name}\n{'PASS' if passed else 'FAIL'}")
        axes[0, col].plot(t, travel * 1000)
        axes[0, col].axhline(fixture.trip * 1000, ls="--", color="gray")
        axes[1, col].plot(t, force, label="Normal")
        axes[1, col].plot(t, data[:, -5], label="Shear", alpha=.8)
        axes[1, col].axhline(12, ls="--", color="gray")
        axes[2, col].plot(t, data[:, 3:3 + len(names)])
        for column, label, color in ((-3, "Aligned", "#23669a"),
                                     (-2, "Contact detected", "#b36b00"),
                                     (-1, "Button in", "#168447")):
            hits = np.flatnonzero(data[:, column])
            if hits.size:
                instant = t[hits[0]]
                for ax in axes[:, col]:
                    ax.axvline(instant, color=color, ls="--", lw=1)
                axes[0, col].text(instant, {-3: .97, -2: .84, -1: .71}[column], label,
                                  color=color, fontsize=8, va="top",
                                  transform=axes[0, col].get_xaxis_transform())
        axes[2, col].set_xlabel("Time (s)")
        print(f"{name}: {'PASS' if passed else 'FAIL'}, travel {travel.max()*1000:.2f} mm, "
              f"peak force {force.max():.2f} N, unintended contact={unwanted}")
        success &= passed
    for row, label in enumerate(("Button travel (mm)", "Contact force (N)", "Commanded torque (N·m)")):
        axes[row, 0].set_ylabel(label)
    axes[1, -1].legend(fontsize=8)
    axes[2, -1].legend(names, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(args.output / "button-force-torque.png", dpi=170)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
