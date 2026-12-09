# AgenticSimulator

AgenticSimulator 让编码 Agent 根据机器人在源环境和固定目标环境中的表现校准源物理。每轮先在目标环境探测一个回合，再根据公开反馈，从同一份源物理出发提出多套调整方案。每套方案登记后物理参数和机制固定，Agent 用本轮探测策略至少完成一次源侧回放，回放次数不限。任务配置中的 `session.training_schedule` 决定何时选择候选续训，以及用哪个策略继续探测。

| 训练模式 | 探测和比较所用策略 | 候选选择与部署验收 |
| --- | --- | --- |
| `after_each_probe`（省略配置时的默认值） | 首轮使用初始策略 P0，后续使用上轮验收的新策略 | 每轮从当轮候选中选择最接近目标现象的一套，记录理由，续训并验收。下一轮以选中的源物理为基线。 |
| `after_all_probes` | 所有轮次都使用 P0 | 全部轮次比较完成后，综合各轮证据，从任意一轮选一套，记录理由，从 P0 续训得到 P1，只验收 P1 一次。 |

## 安装与资源准备

在 Linux 上从仓库根目录操作。使用已安装该任务所需 Isaac Sim、Isaac Lab 和 PyTorch 的 Python 环境，并确保宿主机可以使用 NVIDIA GPU 和 Docker。举方块任务还使用 RSL-RL，已有任务文档记录了 Isaac Sim 4.5 和 RSL-RL 2.3.1 的组合。[举方块环境说明](AgenticSimulator/tasks/lift_cube/IsaacLab-Arena/README.md)

在所选环境中以可编辑模式安装调度器，启动器会直接读取本仓库中的任务和工作区模板。单独构建编码 Agent 的容器镜像。两个任务都使用下列镜像标签。

```bash
python -m pip install -e .
docker build -t embodiedevo-agent:latest docker/agent
```

运行前准备好所选任务的场景资产、初始策略权重和配套的 `policy/params/` 参数。下表路径相对于仓库根目录。凭据存放在仓库外，启动器通过 `AGENTICSIMULATOR_CODEX_HOME` 选择 Codex 配置目录。[Codex 配置步骤](docs/CODEX_API.md)

| 任务 | 场景资产目录 | 初始策略文件 |
| --- | --- | --- |
| 举方块 | `AgenticSimulator/assets/` | `AgenticSimulator/tasks/lift_cube/policy/model.pt` |
| 击球穿孔 | `AgenticSimulator/tasks/strike_ball/assets/` | `AgenticSimulator/tasks/strike_ball/policy/network.pt` |

## 启动一次校准会话

在仓库根目录执行下列命令启动击球穿孔任务，每次指定一个以年月日时分（`YYYYMMDDHHMM`）开头的新目录。调度器在该目录保存任务配置、Agent 工作区、日志和实验结果。

```bash
agenticsimulator --config AgenticSimulator/tasks/strike_ball/task.toml \
  --run-dir "AgenticSimulator/runs/$(date +%Y%m%d%H%M)_strike_ball"
```

击球任务当前设置了 `training_schedule = "after_all_probes"`、`target_probe_count = 4` 和 `source_candidates_per_round = 3`。按此配置，P0 探测 4 轮，每轮比较 3 套源物理方案，最后只续训一次。宿主用 P1 在固定目标环境验收 100 个回合，以球被击中并完整穿孔的回合比例计算成功率。目标探测在进程启动时占用一次探测配额，验收批次单独计数。[击球任务配置](AgenticSimulator/tasks/strike_ball/task.toml)

也可以用 `python -m AgenticSimulator.orchestrator` 加上相同参数启动。默认使用启动命令所用的 Python 运行仿真。如果调度器与仿真器分别安装在两个环境中，可以在任务现有的 `[experiment]` 表中用 `python` 指定仿真解释器路径。

## 查看实验记录

运行目录中的 `runtime-result.json` 记录会话结束原因、进程退出状态和清理情况。`session-result.json` 的 `rounds` 保存每轮的目标探测请求、候选及其回放记录（`candidates`）。在发生训练和验收的轮次中，查看 `candidate_id`、`selection_reason`、`policy_id` 和 `validation` 可了解选定方案、理由、新策略和成绩。`candidate_round` 是候选最初登记的轮次，从 1 开始。例如，统一续训模式若最终选中首轮候选，训练和验收结果在最后一轮，`candidate_round` 为 1。

工作区中的 `observations/<request_id>/result.json` 保存对应请求的公开反馈。探测公开的字段和文件由 `[experiment.target_feedback]` 指定，验收汇总由 `[experiment.target_feedback.validation]` 指定。[工作区操作手册](AgenticSimulator/Workspace/tools.md)

第三方材料及其来源见[第三方说明](THIRD_PARTY_NOTICES.md)。
