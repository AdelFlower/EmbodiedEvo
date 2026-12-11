"""Sequential joint and outcome PPO using measured target flights."""

import json
import math
import shutil

import torch

from AgenticSimulator.tasks.strike_ball.ppo_network import FrozenStrikeNetwork
from AgenticSimulator.tasks.strike_ball.ppo_shot import ShotPPO
from AgenticSimulator.tasks.strike_ball.scene import HOLE_RADIUS, SAMPLE_X, SAMPLE_Z

from .shot_feedback import CLEARANCE, ShotFeedback


X_BIN_EDGES = tuple(round(SAMPLE_X[0] + i * (SAMPLE_X[1] - SAMPLE_X[0]) / 4, 8) for i in range(5))
RIGHT_EDGES = (0.25, 0.275, 0.30, 0.325, 0.35)


def x_bins(x, edges=X_BIN_EDGES):
    # Include both outer endpoints and assign internal boundaries to the upper bin.
    indices = torch.bucketize(x.contiguous(), x.new_tensor(edges[1:-1]), right=True)
    for i in range(len(edges) - 1):
        yield dict(x_min_m=edges[i], x_max_m=edges[i + 1]), (indices == i) & (x >= edges[0]) & (x <= edges[-1])


def median_mm(values):
    finite = values[values.isfinite()]
    return float(finite.median() * 1000) if len(finite) else None


class TargetTrainer:
    group = 32

    def __init__(self, env, base, directory):
        self.env = env
        self.base = base.requires_grad_(False).to(env.device).eval()
        self.directory = directory
        self.feedback = ShotFeedback(env)
        self.half_range = env.hole.new_tensor([(b - a) / 2 for a, b in (SAMPLE_X, SAMPLE_Z)])
        self.scales = env.hole.new_tensor([0.035] * 6 + [0.10] * 6 + [0.035])
        self.learner = ShotPPO(env.device, len(self.scales))
        self.seconds = env.step_dt * torch.arange(env.max_episode_length, device=env.device)
        self.edge_positions = env.hole.new_empty((0, 3))
        self.continuation = False
        self.focus_band = 0
        self.demo_positions = env.hole.new_empty((0, 3))
        self.demo_actions = env.hole.new_empty((0, len(self.scales)))
        self.updates_executed = 0
        env.record_contact_geometry = True

    def position_groups(self, size, sample_edges=False):
        env = self.env
        positions = (env.held_state[:, :3] - env.scene.env_origins)[::size].clone()
        if sample_edges and self.continuation:
            # Keep a random half of the groups on the original uniform distribution.
            low, high = RIGHT_EDGES[self.focus_band:self.focus_band + 2]
            count = len(positions) // 2
            if len(positions) == 1:
                count = int(torch.rand((), device=env.device) < 0.5)
            ids = torch.randperm(len(positions), device=env.device)[:count]
            positions[ids, 0] = low + (high - low) * torch.rand(count, device=env.device)
        elif sample_edges and len(self.edge_positions):
            # Each group has a 25% chance of replaying a frozen-policy near miss.
            mask = torch.rand(len(positions), device=env.device) < 0.25
            ids = torch.randint(len(self.edge_positions), (len(positions),), device=env.device)
            positions = torch.where(mask[:, None], self.edge_positions[ids], positions)
        return positions.repeat_interleave(size, dim=0)

    @torch.no_grad()
    def shoot(self, positions, sigma=0., with_control=False, residual=None):
        env = self.env
        state = env.held_state.clone()
        state[:, :3] = env.scene.env_origins + positions
        env.ball.write_root_state_to_sim(state)
        env.held_state.copy_(state)
        env.previous_pos.copy_(state[:, :3])
        self.feedback.begin()
        start = (state[:, :3] - env.hole)[:, [0, 2]] / self.half_range
        mean = self.learner.actor(start)
        action = mean.clone()
        if residual is not None:
            action += residual
        if sigma:
            action += sigma * torch.randn_like(mean)
        if with_control:
            # Slot 0 uses all frozen parent branches, excluding only the new branch.
            correction = self.learner.actor.outcome_adjustments[-1](start[::self.group])
            action[::self.group] = mean[::self.group] - correction
        controls = action * self.scales
        duration = env.step_dt * env.max_episode_length
        clock = (self.seconds[None, :] + controls[:, 12:]).clamp(0., duration)
        context = start[:, None, :].expand(-1, env.max_episode_length, -1)
        swing = self.base(context, clock[:, :, None])
        commands = swing * (1 + controls[:, None, 6:12]) + controls[:, None, :6]
        commands /= env.cfg.actions.arm.scale
        for step in range(env.max_episode_length):
            _, _, _, _, extras = env.step(commands[:, step])
        shot = extras["shot"]
        return start, mean, action, self.feedback.score(shot), shot

    def fit_outcome(self, samples):
        env = self.env
        contexts, offsets, contacts, distances, edges = [], [], [], [], []
        forecast_errors = []
        for begin in range(0, samples, env.num_envs):
            positions = self.position_groups(1)
            start, _, _, _, shot = self.shoot(positions)
            take = min(env.num_envs, samples - begin)
            offset = self.feedback.offset[:take]
            valid = offset.isfinite().all(dim=1)
            contexts.append(start[:take][valid])
            offsets.append(offset[valid])
            difference = self.feedback.forecast[:take] - self.feedback.measured_mid[:take]
            forecast_errors.append(difference[difference.isfinite().all(dim=1)])
            contacts.append(shot["contact_substep"][:take][valid].float())
            distances.append(shot["contact_plane_distance"][:take][valid])
            near_miss = valid & ~shot["passed"][:take] & (offset.norm(dim=1) <= 2 * HOLE_RADIUS)
            edges.append(positions[:take][near_miss])
        self.edge_positions = torch.cat(edges)
        start = torch.cat(contexts)
        if len(start) < 128:
            raise RuntimeError(f"Only {len(start)}/{samples} measured approaches for outcome fitting (need 128)")
        branch = self.learner.actor.add_outcome_adjustment()
        metrics = branch.fit_outcomes(start, torch.cat(offsets), torch.cat(contacts), torch.cat(distances))
        if self.continuation:
            self.learner.actor.requires_grad_(False)
            branch.policy.requires_grad_(True)
            self.learner.stage = "outcome"
            self.learner.actor_optimizer = torch.optim.Adam(branch.policy.parameters(), lr=0.0004)
        else:
            self.learner.select_actor_parameters("outcome")
        metrics.update(shots=samples, near_misses=len(self.edge_positions))
        errors = torch.cat(forecast_errors)
        metrics["forecast_check_count"] = len(errors)
        if len(errors):
            metrics["forecast_median_error_mm"] = median_mm(errors.norm(dim=1))
            metrics["forecast_p90_error_mm"] = float(torch.quantile(errors.norm(dim=1), 0.9) * 1000)
            metrics["forecast_median_bias_xy_mm"] = (1000 * errors.median(dim=0).values).tolist()
        (self.directory / "outcome_fit.json").write_text(json.dumps(metrics, indent=2))

    def save(self, name, count):
        env = self.env
        bundle = dict(format="strike-ball-ppo-network-v1", actor=self.base.state_dict(),
                      adjustment=self.learner.actor.state_dict(), adjustment_basis="joint-gain",
                      adjustment_scale=self.scales.tolist(), ball_half_range=self.half_range.tolist(),
                      outcome_adjustments=len(self.learner.actor.outcome_adjustments),
                      joint_action_scale=env.cfg.actions.arm.scale, native_updates=count,
                      episode_seconds=env.step_dt * env.max_episode_length)
        path = self.directory / name
        temporary = path.with_suffix(".pt.tmp")
        torch.save(bundle, temporary)
        temporary.replace(path)
        return path

    @torch.no_grad()
    def evaluate(self, checkpoint, seed, episodes=100):
        env = self.env
        policy = FrozenStrikeNetwork(torch.load(checkpoint, map_location="cpu", weights_only=True), env.device)
        obs = env.reset(seed=seed)[0]["policy"]
        starts, passed, hits, offsets_m = [], [], [], []
        while len(passed) < episodes:
            take = min(episodes - len(passed), env.num_envs)
            starts.extend((env.held_state[:take, :3] - env.scene.env_origins[:take]).tolist())
            self.feedback.begin()
            for _ in range(env.max_episode_length):
                observation, _, _, _, extras = env.step(policy(obs))
                obs = observation["policy"]
            passed.extend(extras["shot"]["passed"][:take].tolist())
            hits.extend(extras["shot"]["hit"][:take].tolist())
            distances = self.feedback.offset[:take].norm(dim=1)
            offsets_m.extend(d if math.isfinite(d) else None for d in distances.tolist())
        return dict(checkpoint=checkpoint.name, seed=seed, starts=starts, passed=passed,
                    hits=hits, offsets_m=offsets_m,
                    episodes=episodes, successes=sum(passed), success_rate=sum(passed) / episodes)

    def restore_parent(self, path, continuation=False):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        branches = bundle.get("outcome_adjustments")
        if (not isinstance(branches, int) or branches < 0 or (branches > 0) != continuation
                or bundle.get("format") != "strike-ball-ppo-network-v1"
                or bundle.get("adjustment_basis") != "joint-gain"
                or bundle.get("adjustment_scale") != self.scales.tolist()
                or bundle.get("ball_half_range") != self.half_range.tolist()
                or bundle.get("joint_action_scale") != self.env.cfg.actions.arm.scale
                or bundle.get("episode_seconds") != self.env.step_dt * self.env.max_episode_length):
            raise ValueError(f"Incompatible parent checkpoint: {path}")
        self.continuation = continuation
        for _ in range(branches):
            self.learner.actor.add_outcome_adjustment()
        self.base.load_state_dict(bundle["actor"])
        self.learner.actor.load_state_dict(bundle["adjustment"])
        parent_updates = int(bundle["native_updates"])
        self.updates_executed = max(self.updates_executed, parent_updates)
        return parent_updates

    @torch.no_grad()
    def search_batch(self, collect=False):
        """Probe the 13 correction axes, propose local corrections, then replay the winner."""
        group, dims = self.group, len(self.scales)
        positions = self.position_groups(group, sample_edges=collect and self.continuation)
        starts = positions.view(-1, group, 3)[:, 0].clone()
        n = len(starts)
        trial = positions.new_zeros(n, group, dims)
        radius = 0.15
        basis = radius * torch.eye(dims, device=positions.device)
        trial[:, 1:1 + dims] = basis
        trial[:, 1 + dims:1 + 2 * dims] = -basis
        trial[:, 1 + 2 * dims:].normal_(std=radius / dims**0.5)
        contexts, means, _, reward, shot = self.shoot(positions, residual=trial.flatten(0, 1))
        offsets = self.feedback.offset.view(n, group, 2)
        contact = shot["contact_substep"].view(n, group)
        same_contact = contact == contact[:, :1]
        pos, neg = slice(1, 1 + dims), slice(1 + dims, 1 + 2 * dims)
        paired = same_contact[:, pos] & same_contact[:, neg]
        # Each column measures the signed change for one positive probe radius.
        columns = 0.5 * (offsets[:, pos] - offsets[:, neg])
        columns = torch.where((paired & columns.isfinite().all(-1))[:, :, None], columns, 0.)
        jac = columns.transpose(1, 2)
        ridge = (0.25 * CLEARANCE)**2 * torch.eye(2, device=positions.device)
        error = offsets[:, 0].nan_to_num().unsqueeze(-1)
        direction = -(columns @ torch.linalg.solve(jac @ columns + ridge, error)).squeeze(-1)
        step = radius * direction / direction.norm(dim=1, keepdim=True).clamp_min(1)
        baseline_miss = offsets[:, 0].norm(dim=1)
        rows = torch.arange(n, device=positions.device)
        probe_score, probe_index = reward.view(n, group).max(dim=1)
        best_probe = trial[rows, probe_index].clone()
        probe_pass = shot["passed"].view(n, group)[rows, probe_index]

        # Try several bounded step sizes plus alternatives for discontinuous contacts.
        scales = torch.tensor([0.25, 0.5, 1., 2., 4.], device=positions.device)
        trial.zero_()
        trial[:, 1] = best_probe
        trial[:, 2:7] = step[:, None] * scales[None, :, None]
        trial[:, 7:12] = best_probe[:, None] + trial[:, 2:7]
        trial[:, 12:].normal_(std=radius / dims**0.5)
        trial[:, 12:] += best_probe[:, None]
        _, _, _, reward, shot = self.shoot(positions, residual=trial.flatten(0, 1))
        passed = shot["passed"].view(n, group)
        cost = trial.square().sum(-1).masked_fill(~passed, float("inf"))
        winner = trial[rows, cost.argmin(1)].clone()
        candidate_pass = passed.any(1)
        winner = torch.where((probe_pass & ~candidate_pass)[:, None], best_probe, winner)
        candidate_pass |= probe_pass
        retry = (starts[:, 0] >= X_BIN_EDGES[-2]) & ~candidate_pass
        if retry.any():
            # Keep the best failed action across both probe batches. Vary its clock
            # by up to two probe radii and perturb the joints at each clock value.
            score, index = reward.view(n, group).max(dim=1)
            anchor = torch.where((score >= probe_score)[:, None], trial[rows, index], best_probe)
            if self.continuation:
                refined, found = self.search_right(positions, starts, contexts[::group], means[::group],
                                                   retry, anchor, baseline_miss)
                winner[found] = refined[found]
                candidate_pass |= found
            else:
                retry_anchor = anchor[retry].unsqueeze(1)
                clock_steps = torch.linspace(-2., 2., group - 1, device=trial.device) * radius
                retry_trials = retry_anchor.expand(-1, group, -1).clone()
                retry_trials[:, 1:, :-1] += torch.randn_like(retry_trials[:, 1:, :-1]) * (radius / dims**0.5)
                retry_trials[:, 1:, -1] += clock_steps
                trial.zero_()
                trial[retry] = retry_trials
                _, _, _, _, retry_shot = self.shoot(positions, residual=trial.flatten(0, 1))
                retry_pass = retry_shot["passed"].view(n, group) & retry[:, None]
                retry_cost = trial.square().sum(-1).masked_fill(~retry_pass, float("inf"))
                found = retry_pass.any(1)
                winner[found] = trial[rows[found], retry_cost.argmin(1)[found]]
                candidate_pass |= found

        # Verify candidate and zero correction at the centre and four 1 mm neighbours.
        nearby = starts[:, None].expand(-1, group, -1).clone()
        for pair, (axis, shift) in enumerate(((0, .001), (0, -.001), (2, .001), (2, -.001)), 1):
            low, high = SAMPLE_X if axis == 0 else SAMPLE_Z
            nearby[:, 2 * pair:2 * pair + 2, axis] = (starts[:, axis:axis + 1] + shift).clamp(low, high)
        trial.zero_()
        trial[:, 1:10:2] = winner[:, None]
        start, _, _, _, shot = self.shoot(nearby.flatten(0, 1), residual=trial.flatten(0, 1))
        passed = shot["passed"].view(n, group)
        baseline = passed[:, 0]
        protected = passed[:, 3:10:2].sum(1) >= passed[:, 2:10:2].sum(1)
        # Slot-level simulation variation can give different results even for identical actions.
        rescued = candidate_pass & winner.ne(0).any(1) & ~baseline & passed[:, 1] & protected
        target = torch.where(rescued[:, None], winner, 0.)
        if collect and self.continuation:
            # Require repeatable centre passes for unchanged parent demonstrations.
            stable = rescued | (baseline & passed[:, 10] & passed[:, 11])
            keep = stable & (starts[:, 0] >= RIGHT_EDGES[0])
            self.demo_positions = torch.cat((self.demo_positions, starts[keep]))
            self.demo_actions = torch.cat((self.demo_actions, (means[::group] + target)[keep]))
            low, high = RIGHT_EDGES[self.focus_band:self.focus_band + 2]
            in_band = (self.demo_positions[:, 0] >= low) & (self.demo_positions[:, 0] < high)
            if self.focus_band < 3 and int(in_band.sum()) >= 8:
                self.focus_band += 1
        return starts, start[::group], target, baseline, baseline | rescued, retry

    @torch.no_grad()
    def search_right(self, positions, starts, contexts, means, retry, anchor, baseline_miss):
        """Search at the centre and three nearby starts for each of eight candidate actions."""
        rows = retry.nonzero().flatten()
        centre = anchor[rows].clone()
        transferred = centre.clone()
        if len(self.demo_positions):
            nearest = torch.cdist(starts[rows][:, [0, 2]], self.demo_positions[:, [0, 2]]).argmin(1)
            source = self.demo_positions[nearest]
            source_ctx = (source - (self.env.hole - self.env.scene.env_origins)[0])[:, [0, 2]] / self.half_range
            # Match the neighbour's actual six joint trajectories. The base swing
            # depends on position, so copying only its gain and bias is insufficient.
            controls = self.demo_actions[nearest] * self.scales
            clock = (self.seconds + controls[:, 12:]).clamp(0., self.env.max_episode_length * self.env.step_dt)

            def swing(ctx):
                return self.base(ctx[:, None].expand(-1, clock.shape[1], -1), clock[:, :, None])

            destination = swing(contexts[rows])
            target = swing(source_ctx) * (1 + controls[:, None, 6:12]) + controls[:, None, :6]
            dx = destination - destination.mean(1, keepdim=True)
            dy = target - target.mean(1, keepdim=True)
            # Regularize low-motion joints towards the demonstrated gain.
            gain = ((dx * dy).mean(1) + 1e-4 * (1 + controls[:, 6:12])) / (dx.square().mean(1) + 1e-4)
            bias = target.mean(1) - gain * destination.mean(1)
            transferred = torch.cat((bias, gain - 1, controls[:, 12:]), dim=1) / self.scales - means[rows]

        nearby = positions.view(-1, 8, 4, 3).clone()
        for slot, axis, delta in ((1, 0, .001), (2, 0, -.001), (3, 2, .001)):
            bounds = SAMPLE_X if axis == 0 else SAMPLE_Z
            nearby[:, :, slot, axis] = (nearby[:, :, slot, axis] + delta).clamp(*bounds)
        residuals = means.new_zeros(len(starts), 8, 4, means.shape[1])
        found = torch.zeros_like(retry)
        winner = anchor.clone()
        miss = baseline_miss[rows]
        local = torch.arange(len(rows), device=rows.device)
        for round_index in range(3):
            # Each quartet uses one action. Slot zero of each group of eight
            # candidates repeats the current centre as a paired comparison.
            radius = (0.15 * (miss.nan_to_num(nan=.04) / CLEARANCE).clamp(1., 8.).sqrt())[:, None, None]
            proposals = centre[:, None, :].expand(-1, 8, -1).clone()
            if round_index == 0:
                proposals[:, 4:] = transferred[:, None]
            noise = torch.randn_like(proposals) * radius / means.shape[1]**0.5
            noise[:, :, -1] *= 2.
            noise[:, 0] = 0.
            if round_index == 0:
                noise[:, 4] = 0.
            proposals += noise
            residuals[rows] = proposals[:, :, None, :].expand(-1, -1, 4, -1)
            shot = self.shoot(nearby.reshape(-1, 3), residual=residuals.reshape(-1, means.shape[1]))[-1]
            passes = shot["passed"].view(-1, 8, 4)[rows, :, 0]
            cost = proposals.square().sum(-1).masked_fill(~passes, float("inf"))
            new = passes.any(1) & ~found[rows]
            winner[rows[new]] = proposals[local[new], cost.argmin(1)[new]]
            found[rows[new]] = True
            if found[rows].all():
                break
            distances = self.feedback.offset.norm(dim=1).view(-1, 8, 4)[rows].nan_to_num(nan=float("inf"))
            improves = (distances < distances[:, :1]).sum(2) >= 3
            score = distances.median(2).values.masked_fill(~improves, float("inf"))
            score[:, 0] = distances[:, 0].median(1).values
            pick = score.argmin(1)
            centre = proposals[local, pick]
            miss = distances[local, pick, 0]
        return winner, found

    def search_examples(self, count, collect=False):
        collected = []
        remaining = count
        while remaining:
            batch = self.search_batch(collect)
            take = min(remaining, len(batch[0]))
            collected.append(tuple(t[:take] for t in batch))
            remaining -= take
        return tuple(torch.cat(parts) for parts in zip(*collected))

    def imitate(self, steps):
        branch = self.learner.actor.outcome_adjustments[-1]
        if not self.label_pools:
            return
        for _ in range(steps):
            # Present both verified rescues and already successful zero targets.
            indices = [pool[torch.randint(len(pool), (128,), device=self.env.device)]
                       for pool in self.label_pools]
            ids = torch.cat(indices)
            prediction = 0.25 * branch.policy(self.teacher_features[ids])
            loss = (prediction - self.teacher_actions[ids]).square().mean()
            self.imitation_optimizer.zero_grad()
            loss.backward()
            self.imitation_optimizer.step()

    def teach_outcome(self, args, parent_updates, reference=None):
        print(f"Fitting the joint policy's shot predictor on {args.outcome_samples} target shots", flush=True)
        self.fit_outcome(args.outcome_samples)
        baseline_path = self.save("outcome_baseline.pt", parent_updates)
        if self.continuation and reference is not None:
            zero = self.evaluate(baseline_path, args.seed + 5000, args.dev_episodes)
            if zero["starts"] != reference["starts"]:
                raise RuntimeError("Parent and zero correction evaluated on different starts")
            with torch.no_grad():
                positions = self.env.hole.new_tensor(zero["starts"])
                context = (positions - (self.env.hole - self.env.scene.env_origins)[0])[:, [0, 2]] / self.half_range
                correction = self.learner.actor.outcome_adjustments[-1](context)
                if torch.count_nonzero(correction):
                    raise RuntimeError("New branch changed parent actions before training")
            (self.directory / "zero_branch_check.json").write_text(json.dumps(dict(
                episodes=len(zero["passed"]), parent_successes=reference["successes"],
                zero_branch_successes=zero["successes"],
                different_outcomes=sum(a != b for a, b in zip(zero["passed"], reference["passed"])),
            ), indent=2))
            self.env.reset(seed=args.seed + 4)
        print(f"Searching target actions for {args.search_positions} training starts", flush=True)
        train_positions, starts, targets, baseline, verified, train_retry = self.search_examples(args.search_positions, collect=True)
        valid = verified.nonzero().flatten()
        branch = self.learner.actor.outcome_adjustments[-1]
        with torch.no_grad():
            self.teacher_features = branch.predict(starts[valid])[2]
        self.teacher_actions = targets[valid]
        pools = (baseline[valid].nonzero().flatten(), (~baseline[valid]).nonzero().flatten())
        self.label_pools = [pool for pool in pools if len(pool)]
        self.imitation_optimizer = torch.optim.Adam(branch.policy.parameters(), lr=0.001)
        # Reserve a separate set of positions; these search labels never enter either optimizer.
        self.env.reset(seed=args.seed + 2)
        print(f"Searching {args.search_holdout} separate comparison starts", flush=True)
        positions, _, _, old_pass, best_pass, held_retry = self.search_examples(args.search_holdout)
        self.env.reset(seed=args.seed + 3)
        self.imitate(args.imitation_steps)
        learned = []
        for chunk in positions.split(self.env.num_envs // self.group):
            # Replay slot zero of each group, at the same simulator origin as its control.
            batch = self.position_groups(self.group)
            batch[:len(chunk) * self.group] = chunk.repeat_interleave(self.group, dim=0)
            shot = self.shoot(batch)[-1]
            learned.append(shot["passed"][::self.group][:len(chunk)])
        learned = torch.cat(learned)
        report = dict(training_positions=len(starts), imitation_updates=args.imitation_steps if len(valid) else 0,
                      zero_targets=int(baseline.sum()),
                      verified_rescues=int((verified & ~baseline).sum()), heldout_positions=len(positions),
                      frozen_successes=int(old_pass.sum()), verified_search_successes=int(best_pass.sum()),
                      distilled_successes=int(learned.sum()), retained=int((learned & old_pass).sum()),
                      recovered=int((learned & ~old_pass).sum()))
        for key, coords, original, searched, retry, distilled in (
            ("training_x_bins", train_positions, baseline, verified, train_retry, None),
            ("heldout_x_bins", positions, old_pass, best_pass, held_retry, learned),
        ):
            report[key] = []
            for bucket, mask in x_bins(coords[:, 0], (*X_BIN_EDGES[:-1], *RIGHT_EDGES[1:]) if self.continuation else X_BIN_EDGES):
                rescued = mask & searched & ~original
                bucket.update(positions=int(mask.sum()), baseline_passes=int(original[mask].sum()),
                              first_search_rescues=int((rescued & ~retry).sum()),
                              retry_positions=int(retry[mask].sum()), retry_rescues=int((rescued & retry).sum()))
                if distilled is not None:
                    bucket["distilled_passes"] = int(distilled[mask].sum())
                report[key].append(bucket)
        (self.directory / "search_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        # The small replay step during PPO is an anchor, not a second full imitation run.
        self.imitation_optimizer.param_groups[0]["lr"] = 1e-5

    def train_stage(self, stage, limit, parent_updates, args, log, reference=None):
        outcome = stage == "outcome"
        sigma = 0.045 if outcome else 0.8
        best = None
        stale = 0
        best_path = self.directory / f"best_{stage}.pt"
        dev_seed = args.seed + 5000
        previous_dev = reference
        if outcome:
            best = self.record_development(stage, "zero_residual", reference, reference)
            baseline_file = "parent.pt" if self.continuation else "outcome_baseline.pt"
            shutil.copyfile(self.directory / baseline_file, best_path)
        self.focus_band = 0
        band_passes = band_episodes = 0
        selected_update = "zero_residual" if outcome else None
        right_history = []
        stalled = False
        for index in range(limit + 1):
            if index:
                positions = self.position_groups(self.group, sample_edges=outcome)
                start, mean, action, reward, shot = self.shoot(positions, sigma, with_control=outcome)
                group = self.group
                offset = self.feedback.offset.view(-1, group, 2)
                deviation = (offset - offset.nanmedian(dim=1, keepdim=True).values).norm(dim=-1)
                if outcome:
                    keep = torch.arange(len(start), device=start.device) % group != 0
                    start, mean, action, reward = start[keep], mean[keep], action[keep], reward[keep]
                    group -= 1
                actor_lr = self.learner.actor_optimizer.param_groups[0]["lr"]
                kl = self.learner.update(start, action, mean, reward, sigma, group)
                if outcome:
                    self.imitate(1)
                measured = self.feedback.measured_mid
                check = (measured - self.feedback.forecast).norm(dim=-1)
                spread = median_mm(deviation)
                miss = median_mm(offset.norm(dim=-1))
                self.updates_executed += 1
                control_passes = int(shot["passed"][::self.group].sum()) if outcome else 0
                total_passes = int(shot["passed"].sum())
                record = dict(stage=stage, stage_update=index, update=self.updates_executed,
                              policy_updates=parent_updates + index,
                              sigma=sigma, spread_mm=spread, miss_mm=miss, kl=kl,
                              actor_lr=actor_lr, mean_update_reward=float(reward.mean()),
                              update_episodes=len(reward), update_passes=total_passes - control_passes,
                              control_episodes=self.env.num_envs - len(reward), control_passes=control_passes,
                              hits=int(shot["hit"].sum()), passes=total_passes,
                              episodes=self.env.num_envs,
                              forecast_check_count=int(check.isfinite().sum()), forecast_error_mm=median_mm(check))
                if self.continuation:
                    low, high = RIGHT_EDGES[self.focus_band:self.focus_band + 2]
                    x = positions[keep, 0]
                    focus = (x >= low) & (x < high)
                    count = int(focus.sum())
                    successes = int(shot["passed"][keep][focus].sum())
                    band_passes += successes
                    band_episodes += count
                    record.update(focus_x_range=[low, high], focus_episodes=count, focus_passes=successes)
                    if index % args.dev_interval == 0:
                        if band_episodes and band_passes >= 0.25 * band_episodes:
                            self.focus_band = min(3, self.focus_band + 1)
                        band_passes = band_episodes = 0
                print(json.dumps(record), file=log, flush=True)
                if index % 5 == 0 and spread is not None:
                    desired = max(2., min(25., 0.4 * miss))
                    factor = max(0.8, min(1.25, desired / max(0.01, spread)))
                    sigma = max(0.002, min(0.15 if outcome else 0.8, sigma * factor))
            check_dev = index % args.dev_interval == 0 or index == limit
            if index and self.updates_executed % 100 == 0:
                self.save(f"network_{self.updates_executed}.pt", parent_updates + index)
            if not check_dev:
                continue
            path = self.save(f"{stage}_current.pt", parent_updates + index)
            dev = self.evaluate(path, dev_seed, episodes=args.dev_episodes)
            rank = self.record_development(stage, index, dev, reference, previous_dev)
            previous_dev = dev
            if self.continuation:
                right_history.append(self.right_progress)
            if best is None or rank > best:
                shutil.copyfile(path, best_path)
                best, stale = rank, 0
                selected_update = index
            elif index:
                stale += 1
            # The training distribution resumes on a distinct seed after each development check.
            self.env.reset(seed=args.seed + 20000 + 2 * index + int(outcome))
            stalled = stale >= args.patience
            if stalled and self.continuation and len(right_history) >= 3:
                # Allow two consecutive median-error improvements in the same difficult
                # band while the rest of the field retains its starting success count.
                recent = right_history[-3:]
                for i in range(1, 4):
                    errors = [bands[i] for _, bands in recent]
                    if (all(error is not None for error in errors) and errors[0] > errors[1] > errors[2]
                            and recent[-1][0] >= self.parent_other_passes):
                        stalled = False
                        break
            if stalled:
                break
        selection = dict(stage=stage, selected_stage_update=selected_update, executed_updates=index,
                         checks_without_improvement=stale,
                         stop_reason="patience" if stalled else "update_budget",
                         development_successes=best[0], development_episodes=args.dev_episodes)
        (self.directory / f"{stage}_selection.json").write_text(json.dumps(selection, indent=2))
        return best_path

    def record_development(self, stage, index, dev, reference, previous=None):
        passed = torch.tensor(dev["passed"], dtype=torch.bool)
        hits = torch.tensor(dev["hits"], dtype=torch.bool)
        offsets = torch.tensor([float("nan") if d is None else d for d in dev["offsets_m"]])
        before = None
        if previous is not None:
            if previous["starts"] != dev["starts"]:
                raise RuntimeError("Cannot compare successive development checks at different starts")
            before = torch.tensor(previous["passed"], dtype=torch.bool)
        details, bins = [], []
        for bucket, mask in x_bins(torch.tensor(dev["starts"])[:, 0]):
            successes, episodes = int(passed[mask].sum()), int(mask.sum())
            bins.append([successes, episodes])
            distances = offsets[mask]
            bucket.update(episodes=episodes, successes=successes, hits=int(hits[mask].sum()),
                          valid_offsets=int(distances.isfinite().sum()), median_miss_mm=median_mm(distances),
                          fail_to_pass=int((mask & ~before & passed).sum()) if before is not None else None,
                          pass_to_fail=int((mask & before & ~passed).sum()) if before is not None else None)
            details.append(bucket)
        right_bins = []
        if self.continuation:
            for bucket, mask in x_bins(torch.tensor(dev["starts"])[:, 0], RIGHT_EDGES):
                bucket.update(episodes=int(mask.sum()), successes=int(passed[mask].sum()),
                              median_miss_mm=median_mm(offsets[mask]))
                right_bins.append(bucket)
            other_passes = sum(bucket["successes"] for bucket in details[:3])
            self.right_progress = other_passes, [bucket["median_miss_mm"] for bucket in right_bins]
            if index == "zero_residual":
                self.parent_other_passes = other_passes
        retained = 0
        if reference:
            if reference["starts"] != dev["starts"]:
                raise RuntimeError("Development starts differ between stages")
            retained = int((torch.tensor(reference["passed"], dtype=torch.bool) & passed).sum())
        record = dict(stage=stage, stage_update=index, successes=dev["successes"], episodes=len(passed),
                      x_bins_successes_and_totals=bins, x_bins=details, joint_successes_retained=retained)
        if self.continuation:
            record.update(right_x_bins=right_bins, parent_successes_retained=retained)
        with (self.directory / "development.jsonl").open("a") as log:
            print(json.dumps(record), file=log)
        print(json.dumps(record), flush=True)
        return dev["successes"], retained, min(w / n for w, n in bins if n)
