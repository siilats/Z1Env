"""Run Z1 button contact in Drake and export the measured forces and motor torques."""
import argparse
from pathlib import Path

import numpy as np
from pydrake.all import JacobianWrtVariable, Meshcat, Simulator
from scipy.spatial.transform import Rotation

from button_force_control import ButtonController
from button_press_scene import DT, FIXTURES, NAMES, build_scene


def simulate(spec, meshcat=None, *, joint_pair=None):
    scene = build_scene(spec, meshcat, joint_pair=joint_pair)
    plant = scene.plant
    active = scene.active
    two_joints = joint_pair is not None
    simulator = Simulator(scene.diagram)
    context = plant.GetMyMutableContextFromRoot(simulator.get_mutable_context())
    scene.gripper.Lock(context)
    if two_joints:
        for index, joint in enumerate(scene.joints):
            if index not in joint_pair:
                joint.Lock(context)
    indices = [joint.velocity_start() for joint in active]
    motor_slots = [plant.GetJointActuatorByName(joint.name(), joint.model_instance()).input_start()
                   for joint in active]
    command = plant.get_actuation_input_port().FixValue(context, np.zeros(len(active)))
    simulator.Initialize()
    controller = ButtonController(scene.alignment, scene.axis, np.full(len(active), 20.))
    if two_joints:
        controller.phase = "align"
        controller.alignment_start = scene.start
    reference_rotation = scene.initial_pose.rotation().matrix()
    rows = []
    unintended_contact = False
    aligned = False
    for tick in range(round((9. if two_joints else 7.) / DT)):
        x = plant.EvalBodyPoseInWorld(context, scene.tip)
        error = Rotation.from_matrix(reference_rotation @ x.rotation().matrix().T).as_rotvec()
        world = plant.world_frame()
        J = plant.CalcJacobianSpatialVelocity(
            context, JacobianWrtVariable.kV, scene.tip.body_frame(), scene.probe_offset, world, world
        )[:, indices]
        if two_joints:
            J[:3] = 0.  # Locked wrist orientation cannot track a separate target.
        contacts = plant.get_contact_results_output_port().Eval(context)
        button_force = np.zeros(3)
        for i in range(contacts.num_hydroelastic_contacts()):
            info = contacts.hydroelastic_contact_info(i)
            surface = info.contact_surface()
            pair = {surface.id_M(), surface.id_N()}
            if pair == {scene.probe, scene.cap}:
                force = info.F_Ac_W().translational()
                button_force += force if surface.id_M() == scene.cap else -force
            elif scene.cap in pair or scene.fixture_geometry.intersection(pair):
                unintended_contact = True
        for i in range(contacts.num_point_pair_contacts()):
            pair = contacts.point_pair_contact_info(i).point_pair()
            if scene.cap in (pair.id_A, pair.id_B) or scene.fixture_geometry.intersection((pair.id_A, pair.id_B)):
                unintended_contact = True
        normal = scene.axis @ button_force
        shear = np.linalg.norm(button_force - normal * scene.axis)
        travel = scene.slider.get_translation(context)
        velocity = plant.GetVelocities(context)[indices]
        gravity = -plant.CalcGravityGeneralizedForces(context)[indices]
        tau = controller.step(DT, x @ scene.probe_offset, error, J, velocity, gravity,
                              max(0., normal), travel >= spec.trip)
        effort = np.empty(len(active))
        effort[motor_slots] = tau
        command.GetMutableData().get_mutable_value().SetFromVector(effort)
        aligned |= two_joints and controller.phase != "align"
        gap = scene.axis @ (scene.center - .004 * scene.axis - (x @ scene.probe_offset))
        rows.append(np.r_[tick * DT, travel, normal, tau, (x @ scene.probe_offset)[2], shear, gap, aligned,
                          controller.phase == "press", travel >= spec.trip])
        simulator.AdvanceTo((tick + 1) * DT)
    if scene.visualizer is not None:
        scene.visualizer.StopRecording()
        scene.visualizer.PublishRecording()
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
