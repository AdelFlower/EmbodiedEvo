"""Train or extend a strike policy on the fixed target, on the host.

python -m AgenticSimulator.tasks.strike_ball_target.train --headless \
    --run-dir AgenticSimulator/runs/YYYYMMDDHHMM_strike_ball_target
"""

import argparse
import json
import shutil
from pathlib import Path

from isaaclab.app import AppLauncher


def open_target(args):
    import yaml
    from AgenticSimulator.tasks.strike_ball.env import StrikeBallEnv
    from AgenticSimulator.tasks.strike_ball.env_cfg import StrikeBallEnvCfg
    from AgenticSimulator.tasks.strike_ball.target import physics

    cfg = StrikeBallEnvCfg()
    # Use the same environment overrides as the grid's fixed target.
    settings = Path(physics.__file__).resolve().parents[1] / "policy/params/env.yaml"
    cfg.from_dict(yaml.safe_load(settings.read_text()))
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    physics.configure(cfg)
    env = StrikeBallEnv(cfg=cfg)
    apply_action = env.action_manager.apply_action

    def apply_target_physics():
        apply_action()
        physics.before_step(env, env.physics_dt)

    env.action_manager.apply_action = apply_target_physics
    return env


def train(args):
    import torch
    from AgenticSimulator.tasks.strike_ball import enter_run_directory
    from AgenticSimulator.tasks.strike_ball.ppo_network import StrikeActor
    from AgenticSimulator.tasks.strike_ball.ppo_warmup import warmup
    from .ppo_corrections import TargetTrainer

    enter_run_directory(args.run_dir)
    output = Path("target_ppo")
    output.mkdir(exist_ok=False)
    continuation = args.parent_checkpoint is not None
    eval_seed = args.seed + (30000 if continuation else 10000)
    eval_episodes = 1000 if continuation else 100
    settings = dict(vars(args), evaluation_seed=eval_seed, development_seed=args.seed + 5000,
                    evaluation_episodes=eval_episodes)
    (output / "config.json").write_text(json.dumps(settings, indent=2, default=str))
    env = open_target(args)
    try:
        env.reset(seed=args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(3)
        base = StrikeActor()
        parent_source = args.parent_checkpoint or args.joint_checkpoint
        if not parent_source:
            warmup(base, env, args.warmup_updates)
        trainer = TargetTrainer(env, base, output)
        with (output / "training.jsonl").open("x") as log:
            parent_path = output / ("parent.pt" if continuation else "best_joint.pt")
            if not parent_source:
                trainer.train_stage("joint", args.joint_updates, 0, args, log)
            else:
                shutil.copyfile(parent_source, parent_path)
            parent_updates = trainer.restore_parent(parent_path, continuation)
            dev_parent = None
            if not args.diagnostic_only:
                dev_parent = trainer.evaluate(parent_path, args.seed + 5000, episodes=args.dev_episodes)
            env.reset(seed=args.seed + 1)
            trainer.teach_outcome(args, parent_updates, dev_parent)
            if args.diagnostic_only:
                trainer.save("distilled.pt", parent_updates)
                return
            best_path = trainer.train_stage("outcome", args.outcome_updates, parent_updates,
                                            args, log, reference=dev_parent)
        checkpoint = output / "network.pt"
        shutil.copyfile(best_path, checkpoint)
        # Use the untouched paired test only after model selection is complete.
        joint = trainer.evaluate(parent_path, eval_seed, eval_episodes)
        (output / ("parent_evaluation.json" if continuation else "joint_evaluation.json")).write_text(json.dumps(joint, indent=2))
        final = trainer.evaluate(checkpoint, eval_seed, eval_episodes)
        if joint["starts"] != final["starts"]:
            raise RuntimeError("Evaluation starts differ between stages; cannot report paired results")
        pairs = list(zip(joint["passed"], final["passed"]))
        final["fail_to_pass"] = sum(not before and after for before, after in pairs)
        final["pass_to_fail"] = sum(before and not after for before, after in pairs)
        if continuation:
            right = [pair for pos, pair in zip(final["starts"], pairs) if pos[0] >= 0.25]
            final["right_episodes"] = len(right)
            final["right_fail_to_pass"] = sum(not a and b for a, b in right)
            final["right_pass_to_fail"] = sum(a and not b for a, b in right)
        (output / "evaluation.json").write_text(json.dumps(final, indent=2))
        print(f"Target passes on paired starts: parent {joint['successes']}/{eval_episodes}, "
              f"outcome {final['successes']}/{eval_episodes}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--warmup-updates", type=int, default=3600)
    parser.add_argument("--joint-updates", type=int, default=1200)
    parser.add_argument("--outcome-updates", type=int, default=600)
    parser.add_argument("--outcome-samples", type=int, default=49152)
    parents = parser.add_mutually_exclusive_group()
    parents.add_argument("--parent-checkpoint", type=Path, help="Freeze a trained target outcome policy and learn a new right-side correction")
    parents.add_argument("--joint-checkpoint", type=Path,
                        help="Start outcome training from a saved target joint-only policy")
    parser.add_argument("--diagnostic-only", action="store_true",
                        help="With a checkpoint, stop after the held-out action-search comparison")
    parser.add_argument("--search-positions", type=int, default=4096)
    parser.add_argument("--search-holdout", type=int, default=512)
    parser.add_argument("--imitation-steps", type=int, default=1500)
    parser.add_argument("--dev-interval", type=int, default=100)
    parser.add_argument("--dev-episodes", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=4,
                        help="Stop a stage after this many development checks without improvement")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 32 or args.num_envs % 32:
        parser.error("--num-envs must be a positive multiple of 32")
    if min(args.warmup_updates, args.joint_updates, args.outcome_updates) < 1:
        parser.error("Each stage needs at least one update")
    if args.outcome_samples < 128:
        parser.error("--outcome-samples must be at least 128")
    if min(args.search_positions, args.search_holdout, args.imitation_steps,
           args.dev_interval, args.dev_episodes, args.patience) < 1:
        parser.error("Search, imitation and development budgets must be positive")
    if args.diagnostic_only and not (args.joint_checkpoint or args.parent_checkpoint):
        parser.error("--diagnostic-only requires a checkpoint")
    if args.parent_checkpoint is not None:
        args.parent_checkpoint = args.parent_checkpoint.expanduser().resolve()
        if not args.parent_checkpoint.is_file():
            parser.error(f"Missing parent checkpoint: {args.parent_checkpoint}")
    if args.joint_checkpoint is not None:
        args.joint_checkpoint = args.joint_checkpoint.expanduser().resolve()
        if not args.joint_checkpoint.is_file():
            parser.error(f"Missing joint checkpoint: {args.joint_checkpoint}")
    if not 0 <= args.seed < 2**32 - 30002 - 2 * max(args.joint_updates, args.outcome_updates):
        parser.error("--seed must leave room for the independent evaluation seed")
    app = AppLauncher(args).app
    try:
        train(args)
    finally:
        app.close()


if __name__ == "__main__":
    main()
