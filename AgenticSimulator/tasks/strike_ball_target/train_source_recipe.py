"""Run the original strike-ball training recipe on the fixed spinning target."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def compare_routed(env, output, baseline_path, seeds):
    import torch
    from AgenticSimulator.tasks.strike_ball.ppo_network import FrozenStrikeNetwork
    from .train_routed import RoutedPolicy, episode

    trained = torch.load(output / "network.pt", map_location="cpu", weights_only=True)
    baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
    with torch.inference_mode(), (output / "paired_evaluation.jsonl").open("x") as log:
        for seed in seeds:
            envs = env.num_envs
            before, after = [], []
            for offset in range(0, 1000, envs):
                take = min(envs, 1000 - offset)
                starts, shot = episode(env, RoutedPolicy(baseline, env.device), seed + offset)
                before.extend(shot["passed"][:take].tolist())
                replay, shot = episode(env, FrozenStrikeNetwork(trained, env.device), seed + offset)
                if not torch.equal(starts[:take], replay[:take]):
                    raise RuntimeError("Comparison policies received different initial positions")
                after.extend(shot["passed"][:take].tolist())
            pairs = list(zip(before, after))
            record = dict(seed=seed, episodes=len(pairs), routed_passes=sum(before),
                          source_recipe_passes=sum(after),
                          gained=sum(b and not a for a, b in pairs),
                          lost=sum(a and not b for a, b in pairs))
            print(json.dumps(record), file=log, flush=True)
            print(json.dumps(record), flush=True)


def train(args, output):
    import torch
    from AgenticSimulator.tasks.strike_ball.ppo_network import StrikeActor
    from AgenticSimulator.tasks.strike_ball.ppo_shot import train_shots
    from AgenticSimulator.tasks.strike_ball.ppo_warmup import warmup
    from AgenticSimulator.tasks.strike_ball.train_network_ppo import evaluate_saved_network
    from .train import open_target

    env = open_target(args)
    try:
        env.reset(seed=args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(3)
        actor = StrikeActor()
        warmup(actor, env.unwrapped, args.warmup_updates, flight_time=args.reference_flight,
               contact_window=args.contact_window)
        train_shots(env, actor.to(env.device), args, output)
        evaluate_saved_network(env, output / "network.pt", args.seed + 10000, args.evaluation_episodes)
        if args.compare_to:
            compare_routed(env, output, args.compare_to, [args.seed + n for n in (94000, 96000, 98000)])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-updates", type=int, default=3600)
    parser.add_argument("--native-updates", type=int, default=1000)
    parser.add_argument("--outcome-after", type=int, default=400,
                        help="Number of joint-only updates before fitting the outcome branch")
    parser.add_argument("--compare-to", type=Path, help="Routed checkpoint for paired evaluation after training")
    parser.set_defaults(align_contact=True, prioritize_misses=True, outcome_samples=49152,
                        reference_flight=0.70, contact_window=0., stop_pass_rate=0.,
                        evaluation_episodes=4096)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 32 or args.num_envs % 32:
        parser.error("--num-envs must be a positive multiple of 32")
    if args.warmup_updates < 1 or not 1 <= args.outcome_after < args.native_updates:
        parser.error("Expected positive warmup and 1 <= outcome-after < native-updates")
    if not 0 <= args.seed <= 2**32 - 100000:
        parser.error("Seed must leave room for independent evaluation")
    if args.compare_to:
        args.compare_to = args.compare_to.expanduser().resolve()
        if not args.compare_to.is_file():
            parser.error(f"Missing comparison checkpoint: {args.compare_to}")
    from AgenticSimulator.tasks.strike_ball import enter_run_directory
    enter_run_directory(args.run_dir)
    output = Path.cwd() / "neural_ppo"
    output.mkdir(exist_ok=False)
    settings = dict(vars(args), environment="strike_ball_target", evaluation_seed=args.seed + 10000)
    (output / "config.json").write_text(json.dumps(settings, indent=2, default=str))
    app = AppLauncher(args).app
    try:
        train(args, output)
    finally:
        app.close()


if __name__ == "__main__":
    main()
