# Z1Env

## Installation

First, clone this package

```bash
git clone https://github.com/BolunDai0216/Z1Env.git
```

Then, install the package using the command below

```bash
cd Z1Env
python3 -m pip install .
```

## Usage

Shortcuts to control the sim screen
https://github.com/Gabo-Tor/pybullet-keyboard-shortcuts
On mac i needed to install proxsuite from source and 
since I have python with pyenv
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DBUILD_PYTHON_INTERFACE=ON  -DCMAKE_INSTALL_PREFIX=$(pyenv prefix)


## How to generate the `.obj` files

- Go to `unitree_ros/robots/z1_description/meshes/visual`
- Load the corresponding `.dae` file in Blender
- Rotate the model by 90 degrees around the x-axis
- Export the model as a `.obj` file
### Drake button press with joint torque output

The Drake example runs the fixed-base Z1 against three simulated spring-loaded
buttons. It detects contact, uses normal-force feedback to adjust the press,
holds until the switch has actuated, then retreats. The simulated switch is
computed from the plunger's travel. The force measurement comes from Drake's
probe-to-plunger contact, independent of the controller's torque command.

From the repository root:

```sh
uv run --no-project --python 3.12 --with drake --with scipy --with matplotlib \
  python examples/hello_world_button_press_drake.py --output z1-button-results --meshcat
```

Open `z1-button-results/button-force-torque.png` or the per-fixture Meshcat HTML
replays. Each CSV records simulated time, button travel, contact force, and the
six requested arm torques in **J1–J6 order, N·m**, plus shear force. Drake freezes the gripper joint
and applies the six commands through the plant's actuation input. The original
PyBullet example remains available.

The controller math in `examples/button_force_control.py` uses NumPy and can be
called from a separate hardware adapter. The Unitree low-level example sends
six torques as the third argument to `setArmCmd(q, qd, tau)`, with the gripper
handled separately. Verify encoder signs and offsets, the TCP and probe frames,
gravity compensation, and the arm's position/velocity gain behavior before
mapping this controller's torque output to that interface. Feeding simulated
torques into an SDK loop that adds its own feedback changes the control law.

The simulated tool is a 3 mm thick stick-on rubber pad on the fixed jaw.
Its 12 mm square footprint is an assumption. The pad uses compliant
hydroelastic contact against a rigid 22 mm panel-button cap inside a single
assembled housing. The rubber modulus (2 MPa) and friction coefficients
(0.85 static, 0.70 dynamic) are starting assumptions for simulation. Measure
the actual parts before treating the simulated forces as hardware predictions.
The example uses convex hulls of
the available OBJ geometry in place of STL collision meshes. Button force is a
simulation observation. Hardware transfer requires a calibrated force signal
or independently validated estimate, and a fixture switch signal. The example
does not connect to hardware. Its simulation gains and limits have not been
validated on a real Z1.

For a simplified press, add `--two-joints` to the Drake command. This locks
J3–J6 and the gripper in the plant. J2 (shoulder pitch) drives the press and J1
(base yaw) corrects lateral error. The fixture normal is aligned with the
initial J2 tool tangent before the run. The plot marks the controller's first
contact detection and the plunger's first switch-threshold crossing separately.
The CSV records both event states alongside the two motor commands. It does not
report constraint reaction torques at the locked joints.
