"""击球任务的固定目标物理，由宿主在启动 Isaac Sim 后加载。"""

import math

import torch
from isaaclab.assets import RigidObject
from isaaclab.utils.math import quat_rotate_inverse
from pxr import PhysxSchema

from AgenticSimulator.tasks.strike_ball.scene import BALL_RADIUS, StrikeBall, spawn_ball


def spawn_target_ball(path, cfg, translation, orientation):
    prim = spawn_ball(path, cfg, translation, orientation)
    body = prim.GetChild("Ball")
    PhysxSchema.PhysxRigidBodyAPI(body).GetLockedRotAxisAttr().Set(0)
    return prim


class TargetBall(StrikeBall):
    # 保留击球检测回调，使用 PhysX 根据质量和几何形状计算的转动惯量。
    _initialize_impl = RigidObject._initialize_impl


def configure(env_cfg):
    """目标侧沿用球的资产质量，开放三轴自旋。"""
    env_cfg.scene.ball.spawn.func = spawn_target_ball
    env_cfg.scene.ball.class_type = TargetBall


def apply_ball_forces(env, *, air_density=1.225, magnus_scale=1.0, drag_coefficient=0.0):
    """在静止空气中按当前自旋计算离拍后的马格努斯力。"""
    ball = env.ball.data
    velocity = ball.root_lin_vel_w
    area_factor = 0.5 * air_density * math.pi * BALL_RADIUS**2
    # F = ½ ρ π r³ k (ω × v)，角速度与线速度均使用世界坐标。
    magnus_w = (area_factor * BALL_RADIUS * magnus_scale) * torch.linalg.cross(
        ball.root_ang_vel_w, velocity, dim=-1
    )
    released = env.hit & ~env.awaiting_separation
    flight_force_w = magnus_w * released[:, None]
    if drag_coefficient:
        flight_force_w -= area_factor * drag_coefficient * velocity.norm(dim=-1, keepdim=True) * velocity
    force_w = torch.where(env.hit[:, None], flight_force_w, env.support[:, 0])
    # Isaac Lab 的外力缓冲区使用刚体局部坐标。
    force_b = quat_rotate_inverse(ball.root_quat_w, force_w)
    env.ball.set_external_force_and_torque(force_b[:, None, :], env.zero_torque)


def before_step(env, dt):
    apply_ball_forces(env)
