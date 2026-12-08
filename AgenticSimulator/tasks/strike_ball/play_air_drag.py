"""Replay the frozen strike policy with free spin, Magnus lift and optional air drag."""

import argparse
import json
import math
import time
from pathlib import Path

from isaaclab.app import AppLauncher

from . import enter_run_directory


def replay(app, args):
    # Isaac/PhysX environment modules require a running Kit application.
    import torch

    from .env import StrikeBallEnv
    from .env_cfg import StrikeBallEnvCfg
    from .ppo_network import FrozenStrikeNetwork
    from .scene import BALL_RADIUS
    from .target import physics

    bundle = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if bundle.get("format") != "strike-ball-ppo-network-v1":
        raise ValueError("Expected a combined strike policy checkpoint")
    policy = FrozenStrikeNetwork(bundle, args.device)

    cfg = StrikeBallEnvCfg()
    physics.configure(cfg)
    cfg.scene.num_envs, cfg.sim.device, cfg.seed = args.num_envs, args.device, args.seed
    env = StrikeBallEnv(cfg=cfg)
    try:
        if args.air_density and (args.magnus_scale or args.drag_coefficient):
            apply_action = env.action_manager.apply_action

            def apply_with_physics():
                apply_action()
                physics.apply_ball_forces(
                    env, air_density=args.air_density, magnus_scale=args.magnus_scale,
                    drag_coefficient=args.drag_coefficient,
                )

            env.action_manager.apply_action = apply_with_physics
        observations, _ = env.reset(seed=args.seed)
        real_time = env.sim.has_gui()
        count = hits = passes = crossings = 0
        error_sum = 0.0
        with torch.inference_mode():
            while app.is_running() and (args.episodes == 0 or count < args.episodes):
                start = time.monotonic()
                observations, _, _, _, extras = env.step(policy(observations["policy"]))
                if "shot" in extras:
                    shot = extras["shot"]
                    n = len(shot["hit"])
                    if args.episodes:
                        n = min(n, args.episodes - count)
                    hits += int(shot["hit"][:n].sum())
                    passes += int(shot["passed"][:n].sum())
                    errors = shot["crossing_error"][:n]
                    measured = errors[errors.isfinite()]
                    crossings += len(measured)
                    error_sum += float(measured.sum())
                    count += n
                    print(f"Episodes {count}, paddle hits {hits}, passes {passes}", flush=True)
                if real_time:
                    time.sleep(max(0.0, env.step_dt - (time.monotonic() - start)))

        report = {
            "checkpoint": str(args.checkpoint),
            "seed": args.seed,
            "air_density_kg_m3": args.air_density,
            "magnus_scale": args.magnus_scale,
            "drag_coefficient": args.drag_coefficient,
            "ball_radius_m": BALL_RADIUS,
            "episodes": count,
            "hits": hits,
            "passes": passes,
            "hit_rate": hits / count if count else None,
            "pass_rate": passes / count if count else None,
            "crossings": crossings,
            "mean_crossing_error_mm": 1000 * error_sum / crossings if crossings else None,
        }
        Path("evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.episodes and count < args.episodes:
            raise RuntimeError(f"Playback ended after {count} of {args.episodes} episodes")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).parent / "policy" / "network.pt")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=10, help="Completed shots to score (0 plays indefinitely)")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--air-density", type=float, default=1.225, help="Still air density in kg/m^3")
    parser.add_argument("--magnus-scale", type=float, default=1.0, help="Magnus force scale (0 disables lift)")
    parser.add_argument("--drag-coefficient", type=float, default=0.0, help="Dimensionless ball drag coefficient (default: 0)")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.episodes < 0:
        parser.error("--num_envs must be positive and --episodes must be nonnegative")
    for value in (args.air_density, args.magnus_scale, args.drag_coefficient):
        if not math.isfinite(value) or value < 0:
            parser.error("--air-density, --magnus-scale and --drag-coefficient must be finite and nonnegative")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    enter_run_directory(args.run_dir)
    app = AppLauncher(args).app
    try:
        replay(app, args)
    finally:
        app.close()


if __name__ == "__main__":
    main()
