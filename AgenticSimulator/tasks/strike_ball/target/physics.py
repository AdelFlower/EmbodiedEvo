"""击球任务的固定目标物理，由宿主在启动 Isaac Sim 后加载。"""

import math

import torch
from isaaclab.assets import RigidObject
from isaaclab.utils.math import quat_rotate_inverse
from pxr import PhysxSchema, UsdPhysics

from AgenticSimulator.tasks.strike_ball.scene import BALL_RADIUS, StrikeBall, spawn_ball


AIR_DENSITY = 1.225  # kg/m³
DRAG_COEFFICIENT = 0.47
DRAG_FACTOR = 0.5 * AIR_DENSITY * DRAG_COEFFICIENT * math.pi * BALL_RADIUS**2
BALL_MASS_KG = 0.005


def spawn_target_ball(path, cfg, translation, orientation):
    prim = spawn_ball(path, cfg, translation, orientation)
    body = prim.GetChild("Ball")
    UsdPhysics.MassAPI(body).GetMassAttr().Set(BALL_MASS_KG)
    PhysxSchema.PhysxRigidBodyAPI(body).GetLockedRotAxisAttr().Set(0)
    return prim


class TargetBall(StrikeBall):
    # 保留击球检测回调，使用 PhysX 根据质量和几何形状计算的转动惯量。
    _initialize_impl = RigidObject._initialize_impl


def configure(env_cfg):
    """目标侧使用 5 克、可自由旋转的球。"""
    env_cfg.scene.ball.spawn.func = spawn_target_ball
    env_cfg.scene.ball.class_type = TargetBall


def before_step(env, dt):
    """每个物理子步保留未击中球的支撑力，对已击中的球施加空气阻力。"""
    velocity_w = env.ball.data.root_lin_vel_w
    speed = velocity_w.norm(dim=-1, keepdim=True)
    drag_w = -DRAG_FACTOR * speed * velocity_w
    force_w = torch.where(env.hit[:, None], drag_w, env.support[:, 0])
    # Isaac Lab 的外力接口使用球体坐标系。
    force_b = quat_rotate_inverse(env.ball.data.root_quat_w, force_w)
    env.ball.set_external_force_and_torque(force_b[:, None, :], env.zero_torque)
