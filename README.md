# AgenticSimulator

AgenticSimulator 让编码 Agent 根据机器人在两个模拟环境里的表现校准源环境。Agent 先用同一策略在源环境和固定的目标环境各运行一个回合，对照反馈，修改源物理实现，然后在该版本上继续训练策略。它可以用目标环境公开的录像观察新策略的表现，再决定继续修改还是提交结果。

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

选择一个任务，在仓库根目录运行对应命令。每次指定一个新目录，目录名以年月日时分（`YYYYMMDDHHMM`）开头。调度器在该目录保存任务配置、Agent 工作区、日志和实验结果。

**举方块**

```bash
agenticsimulator --config AgenticSimulator/tasks/lift_cube/task.toml \
  --run-dir "AgenticSimulator/runs/$(date +%Y%m%d%H%M)_lift_cube"
```

**击球穿孔**

```bash
agenticsimulator --config AgenticSimulator/tasks/strike_ball/task.toml \
  --run-dir "AgenticSimulator/runs/$(date +%Y%m%d%H%M)_strike_ball"
```

也可以用 `python -m AgenticSimulator.orchestrator` 加上相同参数启动。每个任务的 `task.toml` 指定模型、GPU、实验次数预算和目标环境允许公开的反馈。默认使用启动命令所用的 Python 运行仿真。如果调度器与仿真器分别安装在两个环境中，可以在任务现有的 `[experiment]` 表中用 `python` 指定仿真解释器路径。

## 查看实验记录

运行目录中的 `runtime-result.json` 记录会话结束原因、进程退出状态和清理情况。要判断策略在任务中的表现，查看工作区中的实验反馈和录像。目标环境的物理实现保存在宿主机上，Agent 只接收任务配置公开的字段和文件。[工作区操作手册](AgenticSimulator/Workspace/tools.md)

第三方材料及其来源见[第三方说明](THIRD_PARTY_NOTICES.md)。
