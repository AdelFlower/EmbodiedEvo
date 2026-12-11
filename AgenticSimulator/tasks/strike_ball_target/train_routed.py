"""Search right-side strokes in the fixed target and export a position-routed policy."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


class RoutedPolicy:
    """Load a routed bundle after starting Isaac Lab. Call once per native control step."""

    def __init__(self, bundle, device):
        from AgenticSimulator.tasks.strike_ball.ppo_network import FrozenStrikeNetwork
        from AgenticSimulator.tasks.strike_ball.scene import HOLE_CENTER

        if bundle["format"] != "strike-routed-v1":
            raise ValueError("Expected a strike-routed-v1 policy")
        self.parent = FrozenStrikeNetwork(bundle["parent"], device)
        self.right = FrozenStrikeNetwork(bundle["right"], device)
        self.origin = torch.tensor([HOLE_CENTER[0], HOLE_CENTER[2]], device=device)
        self.threshold = bundle["threshold_x"]
        self.left_cells = bundle.get("left_cells")
        if self.left_cells is not None:
            self.left_cells = self.left_cells.to(device)
        self.bank = {k: v.to(device) for k, v in bundle.get("bank", {}).items()}
        self.kind = bundle.get("kind", "routed")
        self.override = None
        self.actions = None

    @torch.no_grad()
    def __call__(self, obs):
        parent = self.parent(obs)
        right = self.right(obs)
        xz = self.origin + self.right.start * self.right.half_range
        reset = obs[:, -1] == 1
        if self.actions is None or reset.any():
            if self.override is not None:
                self.actions, self.contact = self.override
            elif self.bank:
                # Use the nearest training anchor, including those verified to need
                # zero correction. Avoid extrapolating beyond the trained region.
                distance, idx = torch.cdist(xz, self.bank["xz"]).min(1)
                active = (xz[:, 0] >= .275) & (distance <= .018)
                self.actions = self.bank["actions"][idx] * active[:, None]
                self.contact = self.bank["contact"][idx]
            else:
                self.actions = obs.new_zeros((len(obs), 13))
                self.contact = obs.new_zeros(len(obs))
        a = self.actions
        t = (1 - obs[:, -1:]) * self.right.episode_seconds
        if self.kind == "joint":
            c = self.right.controls + a * self.right.adjustment_scale
            clock = (t + c[:, 12:]).clamp(0, self.right.episode_seconds)
            swing = self.right.actor(self.right.start, clock)
            corrected = (swing * (1 + c[:, 6:12]) + c[:, :6]) / self.right.joint_scale
            right = torch.where(a.ne(0).any(1, keepdim=True), corrected, right)
        elif self.kind == "local":
            # Compact, smooth joint position and velocity changes near contact.
            # The timing adjustment moves the centre of this correction window.
            phase = (t - self.contact[:, None] - .035 * a[:, 12:]) / .15
            window = (1 - phase.square()).clamp_min(0).square()
            right = right + window * (.035 * a[:, :6] + .10 * phase * a[:, 6:12]) / self.right.joint_scale
        use_right = xz[:, 0] >= self.threshold
        if self.left_cells is not None:
            use_right |= self.left_cells[left_cell(xz, self.threshold)]
        return torch.where(use_right[:, None], right, parent)


def left_cell(xz, threshold):
    from AgenticSimulator.tasks.strike_ball.scene import SAMPLE_X, SAMPLE_Z
    x = ((xz[:, 0] - SAMPLE_X[0]) * 6 / (threshold - SAMPLE_X[0])).floor().long().clamp(0, 5)
    z = ((xz[:, 1] - SAMPLE_Z[0]) * 4 / (SAMPLE_Z[1] - SAMPLE_Z[0])).floor().long().clamp(0, 3)
    return x * 4 + z


def learn_left_cells(env, bundle, seed, directory):
    """Compare both existing strokes on paired training starts in 24 spatial cells."""
    gains = []
    for i in range(4):
        net = RoutedPolicy(dict(bundle, right=bundle["parent"]), env.device)
        starts, parent = episode(env, net, seed + i)
        before = parent["passed"].clone()
        net = RoutedPolicy(dict(bundle, parent=bundle["right"]), env.device)
        paired, other = episode(env, net, seed + i)
        if not torch.equal(starts, paired):
            raise RuntimeError("Unpaired selector training starts")
        left = starts[:, 0] < bundle["threshold_x"]
        cells = left_cell(starts[left][:, [0, 2]], bundle["threshold_x"])
        gain = other["passed"][left].long() - before[left].long()
        gains.append(gain.new_zeros(24).scatter_add_(0, cells, gain))
    gains = torch.stack(gains)
    selected = (gains[:2].sum(0) > 0) & (gains[2:].sum(0) > 0)
    write_json(directory / "left_selector.json", dict(net_gains=gains.tolist(), use_right=selected.tolist()))
    return selected.cpu()


def episode(env, policy, seed, feedback=None, positions=None):
    obs = env.reset(seed=seed)[0]["policy"]
    if positions is not None:
        state = env.held_state.clone()
        state[:, :3] = positions + env.scene.env_origins
        env.ball.write_root_state_to_sim(state)
        env.held_state.copy_(state)
        env.previous_pos.copy_(state[:, :3])
        obs = env.observation_manager.compute()["policy"]
    starts = (env.held_state[:, :3] - env.scene.env_origins).clone()
    if feedback is not None:
        feedback.begin()
    for _ in range(env.max_episode_length):
        observation, _, _, _, extras = env.step(policy(obs))
        obs = observation["policy"]
    return starts, extras["shot"]


@torch.no_grad()
def search(env, bundle, kind, anchors, contact, args, directory):
    from .shot_feedback import CLEARANCE
    from AgenticSimulator.tasks.strike_ball.scene import SAMPLE_X, SAMPLE_Z

    feedback = args.feedback
    policy = RoutedPolicy(dict(bundle, kind=kind), env.device)
    groups, width, dim = len(anchors), 32, 13
    positions = anchors.repeat_interleave(width, dim=0)
    centre = anchors.new_zeros((groups, dim))
    std = torch.ones_like(centre) * .65
    best = centre.clone()
    best_score = centre.new_full((groups,), -float("inf"))
    rows = torch.arange(groups, device=env.device)
    rng = torch.Generator(device=env.device).manual_seed(args.seed + 101)
    ledger = []
    for i in range(args.rounds):
        args.release_velocity.fill_(float("nan"))
        args.release_spin.fill_(float("nan"))
        draws = torch.randn((groups, width, dim), generator=rng, device=env.device)
        trial = (centre[:, None] + std[:, None] * draws).clamp(-4, 4)
        trial[:, 0] = best
        trial[:, 1] = 0
        policy.override = trial.flatten(0, 1), contact.repeat_interleave(width)
        _, shot = episode(env, policy, args.seed + 20 + i, feedback, positions)
        miss = feedback.offset.norm(dim=1)
        # Retain directional flight data and use the true pass as the highest rank.
        score = torch.where(miss.isfinite(), -torch.log1p((miss + .005 * feedback.slope) / CLEARANCE),
                            feedback.score(shot) - 20)
        score = torch.where(shot["passed"], 5 + 1 / (1 + miss.nan_to_num(nan=1.) / CLEARANCE), score)
        score = score.reshape(groups, width)
        values, ids = score.topk(6, dim=1)
        elite = trial[rows[:, None], ids]
        centre = elite.mean(1)
        std = elite.std(1).clamp(.07, 1.5)
        better = values[:, 0] > best_score
        best[better] = elite[better, 0]
        best_score = torch.maximum(best_score, values[:, 0])
        ledger.append(dict(actions=trial.cpu(), offset_m=feedback.offset.cpu().clone(),
                           release_velocity=args.release_velocity.cpu().clone(),
                           release_spin=args.release_spin.cpu().clone(),
                           passed=shot["passed"].cpu(), score=score.cpu()))
        print(f"{kind} search {i + 1}/{args.rounds}: {int((best_score >= 5).sum())}/{groups} anchors passed", flush=True)
    torch.save(dict(anchors=anchors.cpu(), contact=contact.cpu(), rounds=ledger), directory / f"{kind}_search.pt")

    # Compare best against zero on matched starts at centre and nearby positions.
    offsets = torch.rand((groups, width // 2, 2), generator=rng, device=env.device) * .004 - .002
    offsets[:, :4] = 0
    paired = positions.view(groups, width, 3).clone()
    for k, axis in enumerate((0, 2)):
        bounds = SAMPLE_X if axis == 0 else SAMPLE_Z
        paired[:, :, axis] = (paired[:, :, axis] + offsets[:, :, k].repeat_interleave(2, 1)).clamp(*bounds)
    actions = torch.zeros_like(trial)
    actions[:, 1::2] = best[:, None]
    policy.override = actions.flatten(0, 1), contact.repeat_interleave(width)
    _, shot = episode(env, policy, args.seed + 900, feedback, paired.flatten(0, 1))
    passed = shot["passed"].view(groups, width)
    control, changed = passed[:, ::2], passed[:, 1::2]
    keep = (changed.sum(1) > control.sum(1)) & (changed[:, :4].sum(1) >= 2) & (changed[:, 4:].any(1))
    write_json(directory / f"{kind}_verification.json", dict(kept=keep.tolist(),
               baseline_passes=control.sum(1).tolist(), candidate_passes=changed.sum(1).tolist()))
    return dict(bundle, kind=kind, bank=dict(xz=anchors[:, [0, 2]].cpu(), contact=contact.cpu(),
                                             actions=(best * keep[:, None]).cpu()))


@torch.no_grad()
def compare(env, bundles, seeds, directory, name):
    totals = {label: 0 for label in bundles}
    with (directory / f"{name}.jsonl").open("x") as log:
        for seed in seeds:
            reference = None
            for label, bundle in bundles.items():
                policy = RoutedPolicy(bundle, env.device)
                starts, shot = episode(env, policy, seed)
                starts = starts[:1000]
                passed = shot["passed"][:1000]
                if reference is None:
                    reference = starts.clone()
                elif not torch.equal(reference, starts):
                    raise RuntimeError("Unpaired evaluation starts")
                totals[label] += int(passed.sum())
                print(json.dumps(dict(seed=seed, policy=label, starts=starts.tolist(),
                                      passed=passed.tolist(), successes=int(passed.sum()))), file=log, flush=True)
    return totals


def run(args):
    from AgenticSimulator.tasks.strike_ball import enter_run_directory
    from AgenticSimulator.tasks.strike_ball.scene import SAMPLE_Y, SAMPLE_Z
    from .train import open_target
    from .shot_feedback import ShotFeedback

    bundle = torch.load(args.baseline, map_location="cpu", weights_only=True)
    if bundle.get("kind", "routed") != "routed":
        raise ValueError("Training requires the original routed baseline")
    enter_run_directory(args.run_dir)
    directory = Path("routed_training")
    if args.phase == "evaluate":
        evaluate_saved(args, bundle, directory)
        return
    directory.mkdir(exist_ok=False)
    args.num_envs = 2048
    write_json(directory / "config.json", dict(seed=args.seed, device=args.device, baseline=str(args.baseline),
               num_envs=args.num_envs, search_rounds=args.rounds, search_rollouts_per_method=args.rounds * 2048))
    env = open_target(args)
    try:
        args.feedback = ShotFeedback(env)
        args.release_velocity = torch.full_like(env.hole, float("nan"))
        args.release_spin = torch.full_like(env.hole, float("nan"))
        observe = env.ball.after_physics_step

        def record_release():
            observe()
            first = args.feedback.released & args.release_velocity[:, 0].isnan()
            args.release_velocity.copy_(torch.where(first[:, None], args.feedback.velocity, args.release_velocity))
            args.release_spin.copy_(torch.where(first[:, None], args.feedback.spin, args.release_spin))

        env.ball.after_physics_step = record_release
        xs = torch.linspace(.276, .349, 8, device=env.device)
        zs = torch.linspace(SAMPLE_Z[0] + .001, SAMPLE_Z[1] - .001, 8, device=env.device)
        x, z = torch.cartesian_prod(xs, zs).T
        anchors = torch.stack((x, torch.full_like(x, SAMPLE_Y), z), 1)
        _, shot = episode(env, RoutedPolicy(bundle, env.device), args.seed, args.feedback,
                          anchors.repeat_interleave(32, dim=0))
        ticks = shot["contact_substep"].reshape(-1, 32).float()
        ticks = ticks.masked_fill(ticks <= 0, float("nan")).nanmedian(1).values
        contact = ticks.nan_to_num(nan=.8 / env.physics_dt) * env.physics_dt
        for kind in ("joint", "local"):
            candidate = search(env, bundle, kind, anchors, contact, args, directory)
            torch.save(candidate, directory / f"{kind}.pt")
        learn_left_cells(env, bundle, args.seed + 910, directory)
    finally:
        env.close()


def evaluate_saved(args, bundle, directory):
    from .train import open_target

    parent = dict(bundle, right=bundle["parent"])
    candidates = dict(parent=parent, routed=bundle)
    for kind in ("joint", "local"):
        candidates[kind] = torch.load(directory / f"{kind}.pt", map_location="cpu", weights_only=True)
    selector = json.loads((directory / "left_selector.json").read_text())
    cells = torch.tensor(selector["use_right"], dtype=torch.bool)
    if cells.any():
        for label in ("routed", "joint", "local"):
            candidates[label + "_selector"] = dict(candidates[label], left_cells=cells)
    args.num_envs = 1000
    env = open_target(args)
    try:
        dev = compare(env, candidates, [args.seed + 1000, args.seed + 1001], directory, "development")
        selected = max(candidates, key=dev.get)
        path = directory / "network.pt"
        torch.save(candidates[selected], path)
        selected_bundle = torch.load(path, map_location="cpu", weights_only=True)
        final = compare(env, dict(parent=parent, routed=bundle, selected=selected_bundle),
                        [args.seed + i for i in (2000, 2001, 2002)], directory, "final")
        result = dict(selected=selected, development_successes_out_of_2000=dev,
                      final_successes_out_of_3000=final, checkpoint=str(path.resolve()))
        write_json(directory / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", default=81042, type=int)
    parser.add_argument("--rounds", default=8, type=int)
    parser.add_argument("--phase", choices=("search", "evaluate"), help=argparse.SUPPRESS)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.baseline = args.baseline.expanduser().resolve(strict=True)
    if not 1 <= args.rounds <= 800 or not 0 <= args.seed < 2**32 - 2003:
        parser.error("Expected 1–800 search rounds and a valid seed with room for evaluation")
    if args.phase is None:
        # Each worker owns one Kit application and one simulation context.
        command = [sys.executable, "-m", "AgenticSimulator.tasks.strike_ball_target.train_routed", *sys.argv[1:]]
        for phase in ("search", "evaluate"):
            subprocess.run([*command, "--phase", phase], check=True)
        return
    app = AppLauncher(args).app
    try:
        with torch.no_grad():
            run(args)
    finally:
        app.close()


if __name__ == "__main__":
    main()
