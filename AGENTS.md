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
configuration at `AgenticSimulator/tasks/<task>/task.toml`. The README contains the setup
and launch commands for [lift_cube](AgenticSimulator/tasks/lift_cube/task.toml) and
[strike_ball](AgenticSimulator/tasks/strike_ball/task.toml).

The host Python environment runs the simulator and training processes. The coding agent
runs in Docker and edits source physics and training code in its workspace. Host-side task
adapters belong in this checkout under `AgenticSimulator/`. Keep target implementations,
private results and GPU access outside the agent container.

## Running and evaluating experiments

- Start each calibration session with an explicit `--config` and a new `--run-dir` whose
  name begins with `YYYYMMDDHHMM`. Keep results, credentials, environments and machine
  configuration outside Git.
- Keep the target environment fixed. Preserve task goals, success checks, action and
  observation conventions, control periods and raw feedback. Publish only the target
  fields and artifacts listed in the task's `[experiment.target_feedback]` table.
- Use the source and target budgets from the selected task configuration. Count each side
  when its simulation process starts. A training run consumes one source experiment.
  Failures after process start still count.
- Keep the record of which source candidate produced each policy. Preserve failed attempts
  and their evidence. Record a rerun separately only when evidence confirms an infrastructure
  failure. A timeout, crash or missing report alone is insufficient evidence.

## Validation

With the user's permission, run the local CPU tests from the repository root when available:

```bash
python -m unittest discover -s AgenticSimulator/tests -v
```

GPU experiments, container builds and model calls are separate operations that require
their respective resources.
