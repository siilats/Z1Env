"""Simulation-independent Cartesian controller that returns J1–J6 torques."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ButtonController:
    """Use normal force feedback in contact and Cartesian impedance elsewhere.

    The axis points into the button. The switch and force are observations
    supplied by the platform, and the gravity term is in motor coordinates.
    """
    start: np.ndarray
    axis: np.ndarray
    torque_limit: np.ndarray
    phase: str = "approach"
    elapsed: float = 0.
    force: float = 0.
    switch_time: float = 0.
    pressed: bool = False
    offset: float = 0.
    desired_force: float = .5
    contact_elapsed: float = 0.
    alignment_start: np.ndarray | None = None
    alignment_progress: float = 0.
    alignment_trim: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False)
    previous_tau: np.ndarray | None = field(default=None, init=False)

    def step(self, dt, position, orientation_error, jacobian, velocity,
             gravity, measured_force, switch):
        self.elapsed += dt
        self.force += min(1., dt / .02) * (measured_force - self.force)
        twist = jacobian @ velocity
        n = self.axis
        if self.phase == "align":
            self.alignment_progress = min(1., self.alignment_progress + dt / 1.4)
            error = self.start - position
            axial = n @ error
            lateral = error - axial * n
            if (self.alignment_progress == 1. and abs(axial) < .0007
                    and np.linalg.norm(lateral) < .004):
                self.phase = "approach"
                self.elapsed = 0.

        if self.phase == "approach":
            self.offset = min(.095, self.offset + .045 * dt)
            if self.force >= .35:
                self.phase = "press"
            elif self.elapsed > 3.:
                self.phase = "retreat"

        if self.phase == "press":
            self.contact_elapsed += dt
            self.switch_time = self.switch_time + dt if switch else 0.
            if self.switch_time >= .18:
                self.pressed = True
                self.phase = "retreat"
            elif self.contact_elapsed > 3.8 or measured_force > 12.:
                self.phase = "retreat"
            else:
                if not switch:
                    self.desired_force = min(5.5, self.desired_force + 3. * dt)
                # Admittance control converts normal force error into a bounded
                # position adjustment. The inner impedance loop is continuous.
                trim = np.clip(.009 * (self.desired_force - self.force), -.020, .020)
                self.offset = np.clip(self.offset + trim * dt, 0., .095)

        if self.phase == "retreat":
            travel = 0. if self.alignment_start is None else n @ (self.start - self.alignment_start)
            self.offset = max(-travel, self.offset - .065 * dt)
            if self.alignment_start is not None:
                self.alignment_trim *= max(0., 1. - dt / .25)

        target = self.start + self.offset * n
        if self.phase == "align":
            target = self.alignment_start + self.alignment_progress * (self.start - self.alignment_start)
        position_error = target - position
        if self.phase == "align":
            self.alignment_trim = np.clip(self.alignment_trim + 500. * position_error * dt, -12., 12.)
        force = 450. * position_error - 35. * twist[3:] + self.alignment_trim
        normal = n @ force
        force += (np.clip(normal, -22., 10.) - normal) * n
        moment = 8. * orientation_error - 1.4 * twist[:3]
        tau = gravity + jacobian.T @ np.r_[moment, force]
        tau = np.clip(tau, -self.torque_limit, self.torque_limit)
        if self.previous_tau is not None:
            limit = 180. * dt
            tau = np.clip(tau, self.previous_tau - limit, self.previous_tau + limit)
        self.previous_tau = tau
        return tau
