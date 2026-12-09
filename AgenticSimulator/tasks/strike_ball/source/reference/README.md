# strike_ball 源环境参考

用 UR10 机械臂的球拍击中静止的球，使球向下完整穿过板上的圆孔。每个回合持续 3 秒。物理子步长为 0.005 秒，每 4 个子步执行一次策略动作，即每秒 50 次动作。

## 如何判断一次击球

源侧回放结果的 `metrics` 来自环境在回合结束、自动重置前保存的 `extras["shot"]`。

| 源侧字段 | 含义 |
| --- | --- |
| `hit` | 球拍在本回合至少有一次有效触球。 |
| `contact_substep` | 首次有效触球的物理子步编号。整回合未击中时为 0。 |
| `crossing_error` | 击中后，球心首次向下穿过板中平面时，与孔中心的水平距离，单位为米。没有观测到该穿越时为 `null`。 |
| `passed` | 原生成功标志。球被击中，向下穿过中平面时留有容纳球半径的间隙，随后球体整体越过板的下表面。 |

例如，`hit=true`、`passed=false` 表示已经触球，但本回合未完成穿孔。源侧可用 `artifacts.trajectory` 对照录像：`step=0` 记录初态，后续每行的 `observation` 和 `policy_action` 对应执行动作前的输入与动作，`state` 对应执行动作后的状态。球与球拍位置字段的后缀 `_w` 表示世界坐标系。

源侧回放和单回合目标探测均提供同步的全景 RGB 录像（`artifacts.videos.overview`）、腕部 RGB 录像（`artifacts.videos.wrist`）和全景深度录像（`artifacts.videos.overview_depth`）。第 0 帧是初态，之后每个控制步采集一帧，末帧在自动重置前采集。目标探测还公开 `steps` 和 `step_dt`。

全景深度与全景 RGB 逐帧、逐像素对齐。深度录像采用固定灰度，近处亮、远处暗，1 至 4 米之间线性映射，超出范围的有效像素使用对应端点的灰度，无有效测量的像素显示为黑色。

## 修改源物理

本目录在工作区中只读。编辑工作区的 `source/physics.py`，把候选运行时需要的辅助文件放在 `source/` 中。宿主会单独归档源候选和 `training/` 配方。

- `configure(env_cfg)` 在创建环境**之前**调用。每次从固定 P0 环境基准开始；训练时先执行训练配方的配置函数，再应用源物理。查看源场景设置时，从 [env_cfg.py](env_cfg.py) 找到物体使用的模型和创建函数，再看 [scene.py](scene.py) 在加载模型后设置了哪些属性。[assets/](assets/) 中有球和机械臂（含球拍）的原始 USD 模型。
- `before_step(env, dt)` 在**每个物理子步**调用。此时原生环境已经应用关节动作，接下来会将场景数据写入仿真并推进 `dt` 秒。源环境在有效触球前托住球，触球后解除支撑。实现逐步作用时，需考虑原生环境写入外力的时机。

## 目标探测、候选比较和训练时机

会话开始时运行 `python scripts/env.py status`。根据返回的 `training_schedule` 选择下表对应的流程，按 `target_probe_count` 完成目标探测轮数，每轮比较 `source_candidates_per_round` 套方案。每轮比较或验收完成后，再查 `next_action` 决定下一步。

| `training_schedule` | 探测与候选比较使用的策略 | 何时续训和验收 |
| --- | --- | --- |
| `after_all_probes` | 每轮均用初始策略 P0 | 所有轮次比较完成后，综合各轮的击球证据，从任意一轮选一套候选，从 P0 续训得到 P1，只验收 P1 一次。 |
| `after_each_probe` | 首轮用 P0，后续用上一轮验收的策略 | 每轮比较完成后，从当轮选一套续训并验收。下一轮以上轮选中的源物理为基线。 |

1. 在 `next_action` 为 `target_probe` 时，运行 `python scripts/env.py rollout --environments target` 做一次新的目标探测。宿主按上表选择策略。用 RGB 录像定位触球、离拍或接近孔口的时刻，记录探测种子。需要判断前后关系时，对照同一帧的全景 RGB 和深度录像。球被球拍或挡板遮住时，该处灰度反映遮挡物的表面。
2. 根据这些现象提出本轮各套调整。每套都从同一份源物理基线出发，在 `source/physics.py` 中实现一次。例如，可以分别尝试两种球质量增量和一种接触摩擦调整。每套实现后用 `python scripts/env.py propose --description "将球质量设为本轮基线的 1.2 倍"` 登记，把说明换成实际改动。读取响应顶层的 `candidate_id`，按编号在 `scratch/` 保存源码副本。
3. 用本轮策略单独回放每个固定候选。例如，若某个登记编号为 `c000002`，探测种子为 43，可以运行 `python scripts/env.py rollout --environments source --candidate-id c000002 --seed 43`。每套至少正常完成一次，可按需重复。分别在源侧和目标侧定位同一击球事件。若前后差异有助于判断，可比较深度录像中可见球面的明暗，用“更靠近相机”或“更远”描述差异，并注明各侧帧号。未穿孔的回合也可作为比较证据。
4. 比较完成后查看 `next_action`。若为 `target_probe`，可以继续回放当轮候选，也可以直接开始下一轮目标探测。在固定 P0 的模式下，后续方案可以从早期候选继续改进，早期版本仍可入选。若为 `train`，按上表的候选范围选择最能重现目标现象的一套。例如，可运行 `python scripts/env.py train --candidate-id c000002 --reason "该方案的出球方向最接近目标录像，其余方案均明显向左偏"`，填写实际的编号和观察依据。
5. 用 `python scripts/env.py validate` 在固定目标环境验收新策略。宿主用一个批次种子初始化 100 个并行环境，每个环境分别采样初态并运行一个回合。宿主按批次种子和环境编号记录各回合的原生穿孔判定 `passed`。收齐 100 个结果后公开完成回合数 `episodes_completed`、成功数 `successes` 和成功率 `success_rate`。例如 73 个环境完整穿孔，成功率就是 0.73。
6. 验收后查看 `next_action`。若为 `target_probe`，用刚验收的策略开始下一轮。若为 `finish`，运行 `python scripts/env.py finish` 提交最终策略及其源候选。

## 两阶段续训

`network.pt` 保存基础挥拍、关节修正（修正1）和唯一的结果修正分支（修正2）。从头训练时，默认在前 120 次关节修正更新之后创建修正2，并根据源环境击球数据拟合其预测器。P0 已完成 160 次原生仿真训练更新，包含这两套修正。

每次从父策略续训都继承两套修正的权重。它们共同生成动作，基础挥拍和已有的触球时刻、孔口偏差预测器保持冻结。工作区 `training/train.py` 的 `configure()` 指定本轮先训练修正1的迭代数（`agent_cfg.outcome_after`），其余预算用于修正2。默认配方在 500 次预算下按下表执行。

| 本轮迭代 | PPO 更新的动作参数 | 训练日志的 `stage` |
| --- | --- | --- |
| 第 1～300 次 | 关节修正网络 `net` | `joint` |
| 第 301～500 次 | 结果修正分支的动作网络 `policy` | `outcome` |

从 P0 完成这 500 次后，累计计数为 660。下一次续训从本轮第 1 次重新训练关节修正。可以根据实验反馈编辑工作区训练配方，保证两个阶段各有至少一次迭代。每轮的 `training_complete.json` 分别记录两阶段的迭代数。首次从 P0 续训会初始化价值网络和优化器，后续 checkpoint 分别保存两套动作修正的优化器状态。训练按 32 个并行环境一组采样，并行环境数须为 32 的正整数倍。

## 修改续训奖励

在工作区 `training/train.py` 的 `configure(env_cfg, agent_cfg)` 中设置 `env_cfg.rewards`。默认配置为空，PPO 使用原有的击球评分和预测模型更新。配置了奖励项后，训练器会为每个并行环境分别累加整拍中每次 `env.step()` 返回的奖励，以这个总分替换默认评分。此时 PPO 只用真实仿真回合更新。训练日志的 `mean_shot_reward` 是这一批回合总分的平均值，`passes` 仍由原生穿孔判定统计。

例如，只奖励回合结束时已完整穿孔的球，可以先在训练配方中定义奖励函数。

```python
from isaaclab.managers import RewardTermCfg


def passed_at_deadline(env):
    final_step = env.episode_length_buf >= env.max_episode_length
    return (final_step & env.passed).float()
```

在现有 `configure(env_cfg, agent_cfg)` 函数末尾追加下面这一行，保留函数中设置的种子和阶段切换点。

```python
env_cfg.rewards = {"pass_at_deadline": RewardTermCfg(func=passed_at_deadline, weight=1.0)}
```

Isaac Lab 在每个控制步计算奖励时已应用权重和步长，训练器直接累加返回值。

## 文件索引

| 参考文件 | 可查内容 |
| --- | --- |
| [env_cfg.py](env_cfg.py)、[mdp.py](mdp.py) | 场景配置、初态采样、35 项策略观测的排列、六关节动作的缩放和限位。 |
| [scene.py](scene.py)、[env.py](env.py) | 球与球拍的创建、接触检测、物理子步更新和完整穿孔的几何判定。 |
| [adapter.py](adapter.py) | 物理接口的调用顺序、单回合执行、轨迹字段、腕部相机的安装位置、双视角录像和全景深度采集。 |
| [ppo_network.py](ppo_network.py)、[ppo_outcome.py](ppo_outcome.py)、[ppo_shot.py](ppo_shot.py) | 基础挥拍与修正量如何组成动作、预测分支如何拟合、PPO 如何评分及恢复训练。 |
| [policy/params/env.yaml](policy/params/env.yaml)、[policy/params/agent.yaml](policy/params/agent.yaml) | P0 环境的时间设置，以及初始续训配方的种子和采样参数。 |
