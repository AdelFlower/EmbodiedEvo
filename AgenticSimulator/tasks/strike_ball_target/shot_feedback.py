"""Target-only flight measurements. All distances are in world metres."""

import math

import torch

from AgenticSimulator.tasks.strike_ball.scene import BALL_RADIUS, BOARD_THICKNESS, HOLE_RADIUS


CLEARANCE = HOLE_RADIUS - BALL_RADIUS


class ShotFeedback:
    def __init__(self, env):
        self.env = env
        # Sample sufficiently early that the observed velocity precedes board contact.
        self.plane_z = env.hole_top[:, 2] + BALL_RADIUS + 0.04
        self.forecast = torch.empty_like(env.hole[:, :2])
        self.measured_mid = torch.empty_like(self.forecast)
        self.slope = torch.empty_like(self.plane_z)
        self.closest = torch.empty_like(self.plane_z)
        self.paddle_distance = torch.empty_like(self.plane_z)
        self.released = torch.empty_like(env.hit)
        self.disturbed = torch.empty_like(env.hit)
        self.previous = torch.empty_like(env.hole)
        self.velocity = torch.empty_like(env.hole)
        self.spin = torch.empty_like(env.hole)
        # Same no-drag Magnus law as strike_ball/target/physics.py.
        mass = env.ball.root_physx_view.get_masses().reshape(-1, 1).to(env.device)
        self.lift = 0.5 * 1.225 * math.pi * BALL_RADIUS**3 / mass
        self.native_callback = env.ball.after_physics_step
        self.begin()
        env.ball.after_physics_step = self.observe

    def begin(self):
        ball = self.env.ball.data
        self.previous.copy_(ball.root_pos_w)
        self.velocity.copy_(ball.root_lin_vel_w)
        self.spin.copy_(ball.root_ang_vel_w)
        self.forecast.fill_(float("nan"))
        self.measured_mid.fill_(float("nan"))
        self.slope.zero_()
        self.closest.fill_(float("inf"))
        self.paddle_distance.fill_(float("inf"))
        self.released.zero_()
        self.disturbed.zero_()

    def observe(self):
        self.native_callback()
        env = self.env
        ball = env.ball.data
        position, velocity = ball.root_pos_w, ball.root_lin_vel_w
        free = env.hit & ~env.awaiting_separation
        gap = (env.paddle_center() - position).norm(dim=1)
        self.paddle_distance.copy_(torch.minimum(self.paddle_distance, gap))
        distance = (position - env.hole_top).norm(dim=1)
        self.closest.copy_(torch.where(free, torch.minimum(self.closest, distance), self.closest))

        # Start from the previous, still airborne sample. Approximate acceleration
        # as constant only on the short final approach, including PhysX's discrete step.
        dt = env.physics_dt
        acceleration = env.gravity + self.lift * torch.linalg.cross(self.spin, self.velocity)
        h = self.previous[:, 2] - env.hole[:, 2]
        down = position[:, 2] < self.previous[:, 2]
        approach = (self.released & free & down & (h > 0) & (position[:, 2] <= self.plane_z)
                    & self.forecast[:, 0].isnan())
        effective_v = self.velocity + 0.5 * dt * acceleration
        discriminant = effective_v[:, 2].square() - 2 * acceleration[:, 2] * h
        denominator = discriminant.clamp_min(0).sqrt() - effective_v[:, 2]
        t = 2 * h / denominator.clamp_min(1e-6)
        valid = approach & (discriminant > 0) & (denominator > 0) & (t <= 0.3)
        t = t.clamp(0, 0.3)[:, None]
        mid = self.previous + t * (effective_v + 0.5 * t * acceleration)
        mid_v = effective_v + t * acceleration
        slope = mid_v[:, :2].norm(dim=1) / (-mid_v[:, 2]).clamp_min(0.05)
        self.forecast.copy_(torch.where(valid[:, None], mid[:, :2] - env.hole[:, :2], self.forecast))
        self.slope.copy_(torch.where(valid, slope, self.slope))

        # Compare the forecast to observed free crossings. Exclude impulses such
        # as rim/board rebounds from the error diagnostic and supervised label.
        tracking = self.forecast[:, 0].isfinite()
        unexpected_dv = (velocity - self.velocity - acceleration * dt).norm(dim=1)
        self.disturbed |= tracking & (unexpected_dv > 0.05)
        drop = self.previous[:, 2] - position[:, 2]
        crosses = (tracking & free & ~self.disturbed & self.measured_mid[:, 0].isnan()
                   & (h >= 0) & (drop > h))
        fraction = (h / drop.clamp_min(1e-8)).clamp(0, 1)
        xy = torch.lerp(self.previous[:, :2], position[:, :2], fraction[:, None])
        self.measured_mid.copy_(torch.where(crosses[:, None], xy - env.hole[:, :2], self.measured_mid))
        self.released |= free
        self.previous.copy_(position)
        self.velocity.copy_(velocity)
        self.spin.copy_(ball.root_ang_vel_w)

    @property
    def offset(self):
        return torch.where(self.measured_mid.isfinite(), self.measured_mid, self.forecast)

    def score(self, shot):
        distance = self.offset.norm(dim=1)
        near_paddle = BALL_RADIUS / (BALL_RADIUS + self.paddle_distance)
        reward = torch.where(shot["hit"], 1., near_paddle)
        reward += self.released.float() * (1 + HOLE_RADIUS / (HOLE_RADIUS + self.closest))
        # Oblique approaches traverse a lateral distance over the board thickness.
        effective_miss = distance + 0.5 * BOARD_THICKNESS * self.slope
        aim = 3 + CLEARANCE / (CLEARANCE + effective_miss)
        reward = torch.where(distance.isfinite(), aim, reward)
        return torch.where(shot["passed"], 5.0, reward)
