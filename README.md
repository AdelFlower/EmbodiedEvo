# AgenticSimulator

AgenticSimulator 让编码 Agent 根据机器人在源环境和固定目标环境中的表现校准源物理。每轮先用当前策略在目标环境探测一个回合，再根据公开反馈，从同一份源物理出发提出多套调整方案。每套方案登记一次，固定参数和机制，用当前策略至少完成一次源侧回放，回放次数不限。Agent 比较各方案与本轮目标现象的差异，选择最接近的一套，记录理由并续训一次。宿主随后在目标环境验收新策略。若还有下一轮，Agent 以上轮选中的源物理为基线，用新策略重新探测。最后一次验收完成后，提交最终策略及其源物理版本。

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

击球穿孔任务已接入按轮验收流程。在仓库根目录执行下列命令，每次指定一个以年月日时分（`YYYYMMDDHHMM`）开头的新目录。调度器在该目录保存任务配置、Agent 工作区、日志和实验结果。

```bash
agenticsimulator --config AgenticSimulator/tasks/strike_ball/task.toml \
  --run-dir "AgenticSimulator/runs/$(date +%Y%m%d%H%M)_strike_ball"
```

击球任务的 `[session]` 中，`target_probe_count = 4` 指定每场会话完成 4 轮目标探测，`source_candidates_per_round = 3` 指定每轮比较 3 套源物理方案。这两个值可独立调整。每个新策略单独验收 100 个回合，以球被击中并完整穿孔的回合比例计算成功率。目标探测在进程启动时占用一次探测配额，验收批次单独计数。[击球任务配置](AgenticSimulator/tasks/strike_ball/task.toml)

也可以用 `python -m AgenticSimulator.orchestrator` 加上相同参数启动。默认使用启动命令所用的 Python 运行仿真。如果调度器与仿真器分别安装在两个环境中，可以在任务现有的 `[experiment]` 表中用 `python` 指定仿真解释器路径。

## 查看实验记录

运行目录中的 `runtime-result.json` 记录会话结束原因、进程退出状态和清理情况。查看 `session-result.json` 的 `rounds`，可以找到每轮的目标探测请求、各套方案及其回放记录（`candidates`）、选定方案（`candidate_id`）、选择理由（`selection_reason`）、新策略和验收成绩。工作区中的 `observations/<request_id>/result.json` 保存对应请求的公开反馈。探测公开的字段和文件由 `[experiment.target_feedback]` 指定，验收汇总由 `[experiment.target_feedback.validation]` 指定。[工作区操作手册](AgenticSimulator/Workspace/tools.md)

第三方材料及其来源见[第三方说明](THIRD_PARTY_NOTICES.md)。
