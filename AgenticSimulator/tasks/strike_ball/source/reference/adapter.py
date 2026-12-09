"""把原生击球环境接入宿主的单回合回放、源侧训练和部署验收。"""

from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from pathlib import Path

from AgenticSimulator.orchestrator.files import append_jsonl, write_json


DEPLOYMENT_EPISODES = 100
DEPTH_PREVIEW_NEAR_M = 1.0
DEPTH_PREVIEW_FAR_M = 4.0


class StrikeBallAdapter:
    """env.yaml 用普通 YAML 字段覆盖 StrikeBallEnvCfg，agent.yaml 保存击球训练器的平铺参数。"""

    def __init__(self, config: dict):
        self.device = config["device"]
        self.checkpoint = Path(config["checkpoint"]).resolve()
        self.params_dir = Path(config.get("params_dir", self.checkpoint.parent / "params"))
        self.env_config_path = config.get("env_config_path")
        self.record_video = config.get("record_video", True)
        self.rollout_num_envs = DEPLOYMENT_EPISODES if config.get("operation") == "validate" else 1
        self.env = None
        self.policy = None

    def _env_config(self, num_envs):
        from .env_cfg import ASSET_DIR, StrikeBallEnvCfg

        if self.env is not None:
            raise RuntimeError("Adapter is already open")
        cfg = StrikeBallEnvCfg()
        # 宿主总会指定固定 P0 基准；单独使用适配器时也支持原生任务默认值。
        if self.env_config_path is not None:
            import yaml

            overrides = yaml.safe_load(Path(self.env_config_path).read_text(encoding="utf-8"))
            cfg.seed = overrides.pop("seed", cfg.seed)
            cfg.from_dict(overrides)
            for spawn in (cfg.scene.ball.spawn, cfg.scene.robot.spawn):
                if not Path(spawn.usd_path).is_absolute() and "://" not in spawn.usd_path:
                    spawn.usd_path = str(ASSET_DIR / spawn.usd_path)
        cfg.scene.num_envs = num_envs
        cfg.sim.device = self.device
        return cfg

    def _build_env(self, cfg, physics, *, record_video):
        from .env import StrikeBallEnv

        # 两侧录像沿用相同的基准视角。
        viewer = deepcopy(cfg.viewer)
        if physics is not None:
            physics.configure(cfg)
        cfg.viewer = viewer
        if record_video:
            from isaaclab.sensors import CameraCfg
            from isaaclab.sim import PinholeCameraCfg

            cfg.scene.wrist_camera = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/UR10_instanceable/wrist_3_link/WristCamera",
                update_period=0.0, width=640, height=480, data_types=["rgb"],
                spawn=PinholeCameraCfg(
                    focal_length=18.0, horizontal_aperture=24.0, clipping_range=(0.01, 10.0),
                ),
                # 镜头沿拍柄前移至腕关节前方，从击球侧斜看拍面中心，拍柄朝画面下方。
                offset=CameraCfg.OffsetCfg(
                    pos=(0.0, 0.146, -0.17), rot=(0.0, 0.0, 0.30070580, 0.95371695), convention="ros",
                ),
            )
        env = StrikeBallEnv(cfg=cfg, render_mode="rgb_array" if record_video else None)
        self.env = env
        if physics is not None:
            apply_action = env.action_manager.apply_action

            def apply_with_physics():
                apply_action()
                # 下一步由原生环境把场景数据写入仿真，再推进一个物理子步。
                physics.before_step(env, env.physics_dt)

            env.action_manager.apply_action = apply_with_physics
        return env

    def open(self, physics=None):
        import torch
        from .ppo_network import FrozenStrikeNetwork

        cfg = self._env_config(num_envs=self.rollout_num_envs)
        bundle = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if bundle.get("format") != "strike-ball-ppo-network-v1":
            raise ValueError("Expected a combined strike policy checkpoint")
        policy = FrozenStrikeNetwork(bundle, self.device)
        self._build_env(cfg, physics, record_video=self.record_video)
        self.policy = policy

    def open_training(self, physics=None, *, num_envs: int, configure=None):
        """训练配方先配置奖励和算法，随后在同一份配置上应用本轮源物理。"""
        import yaml

        cfg = self._env_config(num_envs)
        # 击球训练器按属性读取参数，与独立训练脚本的 argparse 用法相同。
        params_file = self.params_dir / "agent.yaml"
        agent_cfg = Namespace(**yaml.safe_load(params_file.read_text(encoding="utf-8")))
        agent_cfg.device = self.device
        if configure is not None:
            configure(cfg, agent_cfg)
        env = self._build_env(cfg, physics, record_video=False)
        return env, agent_cfg

    def _state(self):
        env = self.env
        return {
            "ball_position_w": env.ball.data.root_pos_w[0].tolist(),
            "ball_velocity_w": env.ball.data.root_lin_vel_w[0].tolist(),
            "paddle_center_w": env.paddle_center()[0].tolist(),
            "joint_position": env.robot.data.joint_pos[0].tolist(),
            "hit": env.hit[0].item(),
            "passed": env.passed[0].item(),
        }

    def _video_frames(self, depth_reader):
        import numpy as np

        env = self.env
        env.sim.render()
        wrist = env.scene["wrist_camera"]
        wrist.update(0.0, force_recompute=True)
        rgb = {
            "overview": env.render(recompute=True),
            "wrist": wrist.data.output["rgb"][0, ..., :3].cpu().numpy(),
        }
        depth = np.asarray(depth_reader.get_data(), dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        return rgb, depth

    def _open_recording(self, output, stack):
        import numpy as np
        import omni.replicator.core as rep
        from imageio_ffmpeg import write_frames

        env = self.env
        # 在全景 RGB 的同一个渲染输出上取深度，共用相机、像素网格和渲染时刻。
        env.render()
        depth_reader = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
        depth_reader.attach([env._render_product])
        stack.callback(depth_reader.detach)
        for _ in range(32):
            rgb, depth = self._video_frames(depth_reader)
            if (all(frame.any() for frame in rgb.values()) and depth.shape == rgb["overview"].shape[:2]
                    and (np.isfinite(depth) & (depth > 0)).any()):
                break
        else:
            raise RuntimeError("Missing initial RGB or aligned overview depth after camera warmup")
        overview_shape = rgb["overview"].shape[:2]
        videos = {}
        for name, frame in {**rgb, "overview_depth": depth}.items():
            height, width = frame.shape[:2]
            video = write_frames(
                str(output / f"{name}.mp4"), (width, height), fps=1 / env.step_dt,
                pix_fmt_in="gray" if name == "overview_depth" else "rgb24",
                codec="libx264", macro_block_size=1, output_params=["-movflags", "+faststart"],
            )
            stack.callback(video.close)
            video.send(None)
            videos[name] = video

        def write_frame(step, rgb, depth):
            if depth.shape != overview_shape or rgb["overview"].shape[:2] != overview_shape:
                raise RuntimeError(f"Overview depth dimensions differ from RGB at step {step}")
            valid = np.isfinite(depth) & (depth > 0)
            # 源侧和目标侧共用灰度范围，便于逐帧比较可见表面的前后关系。
            scale = (DEPTH_PREVIEW_FAR_M - np.clip(depth, DEPTH_PREVIEW_NEAR_M, DEPTH_PREVIEW_FAR_M))
            scale /= DEPTH_PREVIEW_FAR_M - DEPTH_PREVIEW_NEAR_M
            preview = np.where(valid, 32 + 223 * scale, 0).astype(np.uint8)
            for name, frame in rgb.items():
                videos[name].send(frame.tobytes())
            videos["overview_depth"].send(preview.tobytes())

        write_frame(0, rgb, depth)

        def record_step(step):
            write_frame(step, *self._video_frames(depth_reader))

        return record_step

    def rollout(self, episode: dict, output_dir: str | Path) -> dict:
        """用请求种子跑一个完整回合，输出重置前的轨迹、录像和原生穿孔结果。"""
        import torch

        if self.policy is None:
            raise RuntimeError("Call open() before rollout()")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "episode.json", episode)
        artifacts = {"episode": "episode.json", "trajectory": "trajectory.jsonl"}
        env = self.env
        observations, _ = env.reset(seed=episode["seed"])

        with ExitStack() as stack, torch.inference_mode():
            trajectory = stack.enter_context((output / "trajectory.jsonl").open("x", encoding="utf-8"))

            def record(sample):
                trajectory.write(json.dumps(sample, allow_nan=False) + "\n")
                trajectory.flush()

            record({"step": 0, "state": self._state()})
            record_step = None
            frames_written = 0
            if self.record_video:
                record_step = self._open_recording(output, stack)
                frames_written = 1  # 三路录像的初态帧已写入。
                artifacts["videos"] = {
                    name: f"{name}.mp4" for name in ("overview", "wrist", "overview_depth")
                }

            compute_reward = env.reward_manager.compute

            def record_before_reset(dt):
                nonlocal frames_written
                rewards = compute_reward(dt)
                # 此时动作已经执行，原生环境还没有清除最后一步的击球状态。
                record({
                    "step": step,
                    "observation": obs[0].tolist(),
                    "policy_action": action[0].tolist(),
                    "clipped_action": env.action_manager.action[0].tolist(),
                    "reward": rewards[0].item(),
                    "state": self._state(),
                })
                if record_step is not None:
                    record_step(step)
                    frames_written += 1
                return rewards

            env.reward_manager.compute = record_before_reset
            stack.callback(setattr, env.reward_manager, "compute", compute_reward)
            for step in range(1, env.max_episode_length + 1):
                obs = observations["policy"]
                action = self.policy(obs)
                observations, _, terminated, truncated, extras = env.step(action)
                if (terminated | truncated)[0].item():
                    shot = extras["shot"]
                    break
            else:
                raise RuntimeError("Strike episode reached its horizon without a native termination")
            if self.record_video and frames_written != step + 1:
                raise RuntimeError(f"Expected a synchronized camera frame for steps 0 through {step}")

        error = shot["crossing_error"][0].item()
        result = {
            "episode_id": episode["episode_id"],
            "seed": episode["seed"],
            "steps": step,
            "step_dt": env.step_dt,
            "metrics": {
                "hit": shot["hit"][0].item(),
                "passed": shot["passed"][0].item(),
                # 原生 +inf 表示本回合没有观测到穿越，JSON 使用 null。
                "crossing_error": None if error == math.inf else error,
                "contact_substep": shot["contact_substep"][0].item(),
            },
            "artifacts": artifacts,
        }
        write_json(output / "result.json", result)
        return result

    def validate_deployment(self, episode: dict, output_dir: str | Path) -> dict:
        """在已加载的策略上完成整批验收；逐回合记录留在宿主的输出目录。"""
        import torch

        if self.policy is None:
            raise RuntimeError("Call open() before validate_deployment()")
        env = self.env
        if env.num_envs != DEPLOYMENT_EPISODES:
            raise RuntimeError(f"Deployment validation requires {DEPLOYMENT_EPISODES} environments")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        batch_seed = episode["seed"]
        with torch.inference_mode():
            observations, _ = env.reset(seed=batch_seed)
            # 击球任务只有统一的回合截止步。每个环境只统计首次结束的那一拍。
            for step in range(1, env.max_episode_length + 1):
                action = self.policy(observations["policy"])
                observations, _, terminated, truncated, extras = env.step(action)
                done = terminated | truncated
                if step < env.max_episode_length and done.any().item():
                    raise RuntimeError("Strike episode ended before its deadline")
            if not done.all().item():
                raise RuntimeError("Incomplete strike validation batch at the episode deadline")
            passed = extras["shot"]["passed"]
            if passed.shape != (DEPLOYMENT_EPISODES,):
                raise RuntimeError("Expected one passage result per validation environment")
            outcomes = passed.tolist()

        for index, success in enumerate(outcomes):
            append_jsonl(output / "episodes.jsonl", {
                "episode_number": index + 1, "env_index": index,
                "batch_seed": batch_seed, "passed": success,
            })

        successes = sum(outcomes)
        result = {
            "episodes_completed": DEPLOYMENT_EPISODES,
            "successes": successes,
            "success_rate": successes / DEPLOYMENT_EPISODES,
        }
        write_json(output / "result.json", result)
        return result

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        finally:
            self.env = None
            self.policy = None
