# AgenticSimulator

## Working agreements

- Before editing, read the relevant code and configuration and check where the code is called.
  Identify the file and logic to change, explain the current behavior, why the change is needed
  and the expected result, then wait for the user's explicit approval of the plan.
- Limit each code change to one script. When a change requires multiple files, list every
  affected file and explain why each edit is necessary before asking for approval.
- Handle edge cases relevant to the request. Never perform hash checks. Obtain explicit
  permission before running any test, including a single test, a regression suite or a smoke test.
- Write for a beginner. Define technical terms on first use. Show a relevant code snippet and
  point to the configuration value or call site that supports the explanation.

## Work Ethic

Users entrust you with important work because they trust you. Live up to that trust. Give each task the care it deserves and resist the temptation to cut corners. Every interaction and every task is an opportunity to show what you can do. If you can do excellent work, why settle for just good enough?

## Project entry points

Before changing execution or evaluation, read the [README](README.md), the
[workspace manual](AgenticSimulator/Workspace/tools.md) and the selected task's
configuration at `AgenticSimulator/tasks/<task>/task.toml`. The README gives setup instructions
and a launch example for the [strike_ball](AgenticSimulator/tasks/strike_ball/task.toml) calibration session.

The host Python environment runs the simulator and training processes. The coding agent
runs in Docker and edits source physics and training code in its workspace. Host-side task
adapters belong in this checkout under `AgenticSimulator/`. Keep target implementations,
private results and GPU access outside the agent container.

## Running and evaluating experiments

- Start each calibration session with an explicit `--config` and a new `--run-dir` whose
  name begins with `YYYYMMDDHHMM`. Keep results, credentials, environments and machine
  configuration outside Git.
- Keep the target environment fixed. Preserve task goals, success checks, action and
  observation conventions, control periods and raw feedback. Use `[experiment.target_feedback]`
  for target probe feedback and `[experiment.target_feedback.validation]` for deployment
  validation feedback. Publish only the fields and artifacts declared for that operation.
- Complete all `session.target_probe_count` rounds. Begin each round with one fresh target
  probe. Use its public feedback to design `session.source_candidates_per_round` distinct
  source physics candidates from a common baseline for that round. Start the first round
  from the initial source.
- Register each candidate once with `propose`. Complete at least one source-only rollout per
  candidate with that round's probe policy. Each candidate's physics stays fixed across
  unlimited rollouts by ID. Use `status.next_action` to determine when to probe or train.
- Follow `session.training_schedule` when choosing a policy and a training candidate.
  - With `after_each_probe`, probe with the latest policy, compare the current round's
    candidates, choose one and train on it. Validate the new policy and use the selected
    source as the next round's baseline.
  - With `after_all_probes`, use P0 for every target probe and candidate comparison. Later
    rounds may build on earlier candidates. Once all comparisons are complete, use the
    evidence from all rounds to select one candidate from any round, train once from P0
    and validate the resulting P1.
- Validate each newly trained policy in the fixed target environment. The task adapter runs
  the batch and determines episode success. Submit the final policy and its source candidate
  when the last validation completes and the session reaches `ready_to_finish`.
- Record each simulation process when it starts. A target probe uses one probe slot, including
  when it subsequently fails. Count deployment validation batches separately from target probes.
- Record the selected candidate, its registration round (`candidate_round`) and the evidence
  supporting the choice for each trained policy. Preserve failed attempts
  and their evidence. Record a rerun separately only when evidence confirms an infrastructure
  failure. A timeout, crash or missing report alone is insufficient evidence.

## Validation

With the user's permission, run the local CPU tests from the repository root when available:

```bash
python -m unittest discover -s AgenticSimulator/tests -v
```

GPU experiments, container builds and model calls are separate operations that require
their respective resources.
