# 实验工具、源物理与训练接口

通过 `python scripts/env.py` 查询状态、登记源物理方案、运行单回合回放（rollout）、续训、部署验收和提交结果。
宿主负责策略加载、仿真、训练和反馈发布。
所有命令示例均在工作区根目录执行。

每次 rollout 都在新建的仿真进程中初始化并运行一个回合。上次实验中的物理
状态、Python 变量和模块状态不会保留到下次实验；工作区代码和已发布的反馈会保留。
每轮训练也在新进程中创建环境，通过最新 checkpoint 继承学习状态，不延续上一轮
环境的物理状态。校准候选与策略登记在同一会话中保留，不提供跨会话恢复。

## 工作区

```text
workspace/
├── instruction.md       # 任务目标与执行要求，只读
├── tools.md             # 本工具手册，只读
├── source/              # 当前源物理候选，可修改
├── training/            # 训练配方，可沿用或修改，每轮训练单独归档
├── reference/           # 源环境的固定参考资料，只读，不进入候选归档
├── scripts/
│   └── env.py           # 实验客户端，只读
├── observations/        # 宿主发布的实验反馈，只读
└── scratch/             # 分析脚本、笔记和临时文件，可修改
```

修改源物理实现时编辑 `source/`，修改奖励、课程和训练代码时编辑 `training/`。
这两个目录分别整体归档为候选。将结果分析和临时文件放在 `scratch/`，不要把
视频、实验结果或无关临时文件放入代码候选中。

`reference/` 提供当前任务的环境配置、场景构建、policy 配置、adapter 和评价
实现，供查阅源环境的工作方式。这里的文件是参考副本，不作为候选代码执行。
参考配置中的值可能被源物理候选覆盖，应结合当前候选理解实际源物理。

容器中的本地 Python 可用于分析已公开的反馈。仿真和训练通过客户端提交给宿主，
不在容器内直接启动 Isaac Sim 或训练程序。

## status：查询状态

```bash
python scripts/env.py status
```

查询状态不会启动实验。返回的 JSON 包含以下字段。

| 字段 | 含义 |
| --- | --- |
| `ok` | 请求是否正常处理 |
| `closed`、`reason` | 会话是否已关闭及当前状态原因 |
| `round_number`、`round_stage` | 从 1 开始的探测轮次及当前阶段 |
| `training_schedule` | `after_each_probe` 表示逐轮续训，`after_all_probes` 表示全部轮次比较完成后统一续训 |
| `next_action` | 当前可以推进会话的动作，见下表 |
| `target_probe_count`、`target_probes_used`、`target_probes_remaining` | 规定的总探测次数、已启动的目标探测次数和剩余次数 |
| `source_candidates_per_round` | 每轮必须登记并比较的不同源物理方案数 |
| `validations_started` | 已启动的目标验收批次数，包括启动后失败的批次 |
| `rounds` | 各轮的基线、探测请求、候选及其回放、训练选定的编号和理由、新策略和验收结果 |
| `latest_policy_id` | 最新成功登记的策略编号，初始为 `default`（P0） |
| `latest_policy_candidate` | 训练出最新策略的源物理候选编号，首轮策略成功登记前为 `null` |
| `training_rounds_completed` | 已成功训练并登记策略的轮数，不含 P0 |
| `training_iterations_per_request` | 当前任务配置规定的每次续训新增迭代数 |
| `training_num_envs_default` | 默认并行环境数量，当前为 4096 |
| `requests_used` | 已登记的执行请求数，不是某一侧的实验次数 |
| `experiments_used` | 两侧实际启动的进程数。源侧包括回放和训练，目标侧包括探测和验收 |
| `latest_request` | 最近登记的执行请求编号 |
| `active_request` | 当前记录为执行中的请求编号；没有则为 `null` |
| `final_candidate` | 已选择的最终候选编号；未选择则为 `null` |
| `final_policy_id` | 最终提交的策略编号；尚未提交或无候选提交时为 `null` |

| `next_action` | Agent 的操作 |
| --- | --- |
| `target_probe` | 用 `rollout --environments target` 开始新一轮探测，可在同一请求中加入源侧基线回放 |
| `compare_candidates` | 完成本轮候选登记，用本轮探测策略逐套单独回放源侧 |
| `train` | 提交选定的候选编号和理由，续训一次 |
| `validate` | 在固定目标环境验收刚登记的新策略 |
| `finish` | 提交最终策略及其训练候选 |
| `null` | 查看当前阶段和会话状态。目标探测执行中可等待结果，会话关闭后可查看结束原因 |

会话开放期间，单独的源侧回放次数不限。统一续训模式的中间轮比较完成后，
`round_stage` 仍为 `awaiting_train`，而 `next_action` 已是 `target_probe`。此时可以继续回放当轮候选，
也可以直接请求下一次目标探测。只有 `next_action` 为 `train` 时才能启动训练。

## 用 propose 登记一套源物理方案

在 `awaiting_train` 阶段，从同一本轮基线准备每套方案。完成一套改动后，在准备下一套前运行：

```bash
python scripts/env.py propose --description "将物体质量设置为本轮基线的两倍"
```

宿主保存当前 `source/` 的完整副本（快照），在成功响应的顶层返回 `candidate_id`。保存这个编号及对应的源码副本，
供后续回放、选择和准备下一轮基线使用。登记会生成请求编号，但不会启动仿真或占用目标探测次数。
普通登记的源码与本轮 `candidates` 中某个版本完全相同时，宿主返回已有编号。名额用完后提交新方案会返回 `candidate_limit_reached`。

通过 `status` 的 `rounds` 查看本轮记录。`base_candidate_id` 记录目标探测启动时训练出最新策略的候选。
固定 P0 探测期间它始终是 `null`。若用早期候选作为后续调整的起点，在 `scratch/` 中记下该编号。
`candidates` 按候选编号列出 `description`、首次登记的 `proposal_request_id`、历次 `rollout_request_ids`。
每个候选的 `source_request_id` 初始为 `null`，获得有效比较记录后指向最近一次使用本轮策略正常完成的源侧回放。

### 修正源回放中报错的候选

候选用本轮探测策略回放时出现执行错误，且此前没有有效比较记录，宿主会在回放响应顶层返回 `can_replace: true`。
根据 `results.source.diagnostic` 和 `results.source.logs` 定位错误，从 `scratch/` 恢复报错候选的完整源码到 `source/`。
保留原方案的物理设想，修正实现后指定旧编号登记。例如，若 `c000002` 在写入参数时传错了索引，可以运行：

```bash
python scripts/env.py propose --replace c000002 --description "保留原参数设定，修正写入参数时索引所在的设备"
```

成功响应的顶层 `candidate_id` 是修正版的新编号。按新编号保存源码副本，并用本轮探测策略回放它。
修正版沿用原名额，其他候选的比较记录仍有效。若修正后的源码与本轮任一已登记版本（包括旧版本）相同，
宿主返回 `candidate_conflict`。登记失败时，原编号仍可在 `status` 中查到。

替换成功后，本轮 `candidates` 中的新版本通过 `replaces` 指向旧编号。
`replaced_candidates` 中保留旧版本的回放记录，`failed_execution_request_id` 指向最近一次记录的本轮策略执行错误，
`replaced_by` 指向接替它的编号。修正版再次报错时，根据新回放的 `can_replace` 决定是否继续修正。

## rollout：使用指定策略观察表现

在 `awaiting_train` 用本轮探测策略观察已登记的方案。将示例编号替换为本轮 `propose` 返回的编号。

```bash
python scripts/env.py rollout --environments source --candidate-id c000002
```

当 `next_action` 为 `target_probe` 时，在固定目标环境探测一次：

```bash
python scripts/env.py rollout --environments target
```

开始时可用 P0 在一次请求中分别运行两侧：

```bash
python scripts/env.py rollout --environments source target --policy-id default --episode-id 0
```

- `--environments` 必填，可指定 source、target 或两侧，每侧最多出现一次。
- `--candidate-id` 在 `awaiting_train` 单独回放源侧时必填，只接受当轮编号。包含目标探测的请求始终省略此参数。
- `--policy-id` 默认为 `latest`，使用最新成功登记的策略；还未生成新策略时使用 P0。
  `default` 始终表示 P0；也可指定训练返回的策略编号，例如 `p000001`。
  参数接受策略标识，不接受模型文件路径。
- `--episode-id` 默认为 `0`，选择宿主配置中的回合条目，不是实验请求编号。
- `--seed` 可选，取值为 `0` 到 `2147483647` 的整数。指定时使用该种子；
  省略时，宿主为本次请求随机生成一个种子，并在响应顶层的 `seed` 中返回。

初始策略和回合条目由宿主任务配置决定，新策略在本会话训练成功后登记。
`after_each_probe` 用最新策略探测，源侧可额外用历史策略作对照。`after_all_probes` 的目标探测
和当轮候选比较均使用 P0。两种模式均可省略 `--policy-id` 让宿主选择本轮探测策略。

`--policy-id` 指定本次回放使用的策略。任务适配器负责加载该策略所需的权重和配置。
两侧都从固定 P0 的 `env.yaml` 恢复基础环境。按编号回放源侧时，每次加载该编号的固定快照。
工作区里即使已经在编辑方案 B，指定 A 仍会运行 A。省略编号的源侧基线回放使用请求时的工作区源码。
目标侧应用宿主固定的目标物理。训练奖励和课程由 `training/` 在训练时配置。

两侧按指定顺序执行，各运行一个完整回合，使用所选的同一 policy 和回合描述。
同一次请求的两侧共用一个种子。`episode_id` 选择预设回合配置，`seed` 控制
任务定义的随机采样；即使回合编号不变，省略 `--seed` 的新请求也会重新生成种子。
种子不改变固定目标的物理参数，也不扩大任务规定的随机采样范围。

需要复查已有条件时，使用之前响应中的种子。例如，首轮 P0 目标探测的 `seed` 为
`123`，登记候选 `c000002` 后可运行：

```bash
python scripts/env.py rollout --environments source --candidate-id c000002 --policy-id default --episode-id 0 --seed 123
```

这里的 policy 和回合编号也应与已有目标反馈一致。分开请求源、目标时，若两次
都省略 `--seed`，宿主会分别生成种子，不能当作同一初始条件的成对实验。
相同种子用于尽量复现采样条件，不保证不同物理实现产生相同轨迹，也不保证
仿真逐步完全确定；仍应结合实际反馈比较。

用 `results.source.candidate_id` 和 `results.source.policy_id` 核对实际回放的版本。
只有本轮已登记候选用本轮策略单独完成源侧回放，才满足该候选的训练前置条件。回合中的任务失败也可以是有效观察。
双侧探测的源侧基线、历史策略回放和执行出错的回放均不计入这项条件。

`reference/` 不随候选归档或复制到候选运行目录。目标单侧请求不保存源候选。
一次只提交一个请求，等待返回后再修改 `source/` 或 `training/`，不在后台并发操作。

### 返回结果

客户端将响应 JSON 打印到终端。正常处理的实验响应包含：

| 字段 | 含义 |
| --- | --- |
| `ok` | 请求中的实验是否均正常执行；不代表任务成功或物理校准完成 |
| `request_id` | 本次执行请求编号 |
| `op` | 本次操作，rollout 响应为 `rollout` |
| `seed` | 本次请求确定的随机种子，两侧共用；复查时通过 `--seed` 指定 |
| `observation_dir` | 本次公开反馈目录，相对于工作区 |
| `results.source` | 源侧结果，请求包含 source 时存在 |
| `results.target` | 目标侧结果，请求包含 target 时存在 |

查看各侧自己的 `ok` 和 `error`。一侧失败时，另一侧可能已有可用结果。
请求被拒绝或执行器发生异常时，响应可能只包含错误信息，不保证存在上述全部字段。

源侧结果包含 adapter 返回的任务数据，执行层另提供候选编号 `candidate_id`、
实际使用的策略编号 `policy_id`、当前最新策略 `latest_policy_id`、进程退出码
`returncode`、反馈文件 `artifacts` 和日志 `logs`。这些字段取决于
实验已完成的阶段，例如候选准备失败时可能没有候选编号。出现可公开的源侧
异常时，还可能包含 `diagnostic`。任务数据的字段及指标含义由具体 adapter 定义。

目标侧返回执行状态、实际使用的策略编号，以及宿主任务配置允许公开的字段和文件。
公开范围不由 Agent 的请求决定，也不保证与源侧相同。仅依据已公开的反馈分析目标，
不尝试读取目标私有文件。

### 读取反馈文件

每次完成处理的执行请求会保存总响应到 `observations/<request_id>/result.json`。
以响应中的 `observation_dir`、`artifacts` 和 `logs` 为准定位文件。
这些返回路径已经相对于工作区，不要再次拼接 `observation_dir`。

`artifacts` 是可嵌套的字典，叶子值为公开文件路径。任务可以在其中提供回合
描述、轨迹、视频或其他反馈；具体键名、文件格式和记录内容由 adapter 定义。
`logs` 提供已公开日志的文件路径。

轨迹的字段、单位、坐标系和采样时机，以及录像的数量、视角和设置，应结合
当前任务的参考资料与 adapter 实现理解。本手册不约定所有任务共用一套状态字段
或相机名称。失败、未启用记录或目标权限限制都可能导致某些文件未提供。

## train：从最新 checkpoint 续训一轮

当 `next_action` 为 `train` 时，按本次会话的模式，从相应轮次的 `candidates` 中选择已有有效回放的编号。

| 模式 | 可选编号及所用证据 |
| --- | --- |
| `after_each_probe` | 在本轮登记并用本轮策略完成回放的候选中，选最接近本轮目标探测的一套，从当前策略续训。 |
| `after_all_probes` | 每轮均用 P0 比较完规定的候选。综合全部目标探测和源回放，从任意一轮选一套，从 P0 续训。 |

例如，若最终选中首轮登记的 `c000002`，在统一续训模式中可直接使用原编号。命令中的编号和理由应替换为实际选择。

```bash
python scripts/env.py train --candidate-id c000002 --reason "比较各轮录像后，该方案最接近目标中观察到的接触后位移"
```

每次训练都要提供 `--candidate-id` 和非空的 `--reason`。新策略登记后，在执行训练的那一轮
`rounds` 条目中查看 `candidate_id`、`candidate_round`（登记该候选的轮次，从 1 开始）、
`source_request_id`（来源轮次中该候选的有效回放）和 `selection_reason`。

- `--num-envs`：可选正整数；每次省略均使用默认值 4096，不继承上次命令的参数。
  手动指定时，并行环境数还需满足当前任务的训练要求，详见 `reference/README.md`。
- 运行 `python scripts/env.py status` 可查看 `training_iterations_per_request`。宿主在每次续训时传入这个预算，每 100 次迭代保存一次 checkpoint。
- 训练在选定候选的源环境中运行，从最新策略的 checkpoint 继续；不提供
  `--policy-id`、目标环境训练、rollout 的回合编号或种子参数。

每次训练使用提交时的 `training/` 快照。可以直接沿用现有配方，也可以先修改再提交。
宿主按选定候选创建源环境，登记此次训练最后的 checkpoint。统一续训模式只生成 P1。
逐轮续训模式从 P0 开始，每完成一次训练便登记一个新策略，依次为 P1、P2 等。
新策略登记后进入 `awaiting_validation`，运行 `python scripts/env.py validate`。
中间 checkpoint 保留在宿主，不单独分配可选策略编号。

### 训练反馈

训练响应的顶层包含 `ok`、`request_id`、`observation_dir`、`op="train"`、
`candidate_id`、`iterations`、`num_envs` 和 `results.source`，不含 rollout 的 `seed`。
以下字段位于 `results.source`，准备失败或执行中断时可能只有部分字段：

| 字段 | 含义 |
| --- | --- |
| `ok`、`error`、`diagnostic` | 执行状态和可公开的错误信息 |
| `candidate_id` | 训练本轮策略所用的已归档源物理版本 |
| `training_candidate_id` | 本轮训练代码快照编号，与物理候选分开归档 |
| `parent_policy_id` | 本轮开始时加载的策略 |
| `policy_id` | 本轮成功登记的新策略编号 |
| `latest_policy_id` | 当前最新成功登记的策略 |
| `iterations`、`num_envs` | 初始训练入口报告的本轮训练量和环境数量 |
| `returncode` | 训练子进程退出码 |
| `artifacts.params` | 已公开的 `env.yaml` 和 `agent.yaml` 配置文件路径 |
| `artifacts.tensorboard` | 已公开的原始 TensorBoard 事件文件路径 |
| `logs` | 已公开的标准输出、错误日志或准备错误文件路径 |

模型文件和宿主路径不作为客户端可选参数；使用返回的策略编号进行 rollout。
配置和训练日志按实际产生的内容发布，训练反馈不包含自动评价结果或训练录像。
训练或策略登记失败时，保留此前成功登记的策略和候选配对。若策略已登记但反馈发布失败，最新策略
可能已经推进；结合返回的编号和 `status` 判断进度，不因 `ok=false` 自动重训。

## validate：部署验收

```bash
python scripts/env.py validate
```

此命令只在 `awaiting_validation` 执行，不接收参数。宿主选择本轮新策略和私有的起始种子。
一次验收在一个目标进程中完成整批回合。批量大小和成功判据由任务适配器定义。
从 `results.target.policy_id` 核对策略，从 `results.target` 读取任务配置公开的汇总字段。
例如，若任务提供 `episodes_completed`、`successes` 和 `success_rate`，它们分别表示完成回合数、成功数和成功比例。

整批完成并发布后，本轮的 `rounds` 条目会记录 `validation_request_id` 和 `validation` 汇总。
即使全部回合都未成功，一次完整验收也可以正常推进阶段。若批次中断或汇总发布失败，查阅请求记录和会话状态。
验收进程启动时，`validations_started` 和 `experiments_used.target` 各增加一次，探测配额保持原值。
逐轮续训模式在中间轮验收后进入下一次目标探测。统一续训模式只验收最终训练出的 P1，
验收完成后 `next_action` 为 `finish`。

## 源物理模块

源物理入口由宿主任务配置指定，位于 `source/` 内。入口文件名和可修改的
环境对象由当前任务决定；初始实现提供以下两个函数：

```python
def configure(env_cfg):
    # 在创建环境前修改源物理配置。
    pass


def before_step(env, dt):
    # 每个物理子步调用，dt 的单位为秒。
    pass
```

`configure(env_cfg)` 在任务 adapter 准备好基础环境配置后、创建环境前调用。
质量、摩擦等创建时参数在这里设置；具体对象和字段由任务的配置与场景实现
决定。候选回放和续训均加载指定编号归档时的代码。

每次创建环境时，宿主从固定 P0 环境基准开始，调用一次物理 `configure`；不会
把上一轮已保存的校准结果作为下一轮基准再叠加一次。训练时，训练配方的
`configure` 先于物理 `configure` 执行。

`before_step(env, dt)` 在每个物理子步中、动作应用之后调用，之后宿主会将场景
数据写入仿真并推进物理。可通过已有 Isaac Sim / Isaac Lab 接口补充新物理机制的
逐步物理作用。纯参数修改可以保持此函数为空；实现不依赖跨回合隐状态。

可以在 `source/` 内组织辅助模块，并通过模块名导入。候选所需的辅助代码应放在
该目录内，不依赖工作区的 `reference/` 路径进行导入。使用已有模拟器接口，
不修改或重新编译引擎。
各轮遵循相同的策略观测与动作约定、控制周期、任务目标、评价规则及录像设置。

## 训练模块

当前任务入口为 `training/train.py`，提供以下两个函数，修改时保留其调用约定：

```python
def configure(env_cfg, agent_cfg) -> None:
    # 原地调整训练环境配置和算法配置。
    ...


def train(env, agent_cfg, checkpoint, output_dir, iterations) -> dict:
    # 加载 checkpoint，续训并保存本轮最后状态，返回结果字典。
    ...
```

每轮训练按以下顺序准备环境和配方：

1. 从固定 P0 的 `env.yaml` 恢复基础环境配置 `env_cfg`，从最新策略的 `agent.yaml`
   恢复算法配置 `agent_cfg`，并设置本轮并行环境数量。
2. 调用当前训练配方的 `configure(env_cfg, agent_cfg)`，按配方调整奖励、课程、
   学习率等。
3. 宿主将 `agent_cfg.save_interval` 设为 100，应用本轮物理候选的配置，创建训练环境。
4. 将环境和配置交给 `train`，加载最新 checkpoint 继续学习。

初始配方沿用 P0 基准中的奖励和课程，以及最新策略对应的 PPO 参数，可以不修改
直接使用。要继续沿用自己调整过的奖励或课程，保留 `training/` 中对应的配置代码；
每轮会在固定基准上重新执行它，不从上一轮保存的 `env.yaml` 自动继承这些改动。

`train` 接收已创建的原生环境 `env`、算法配置 `agent_cfg`、最新策略文件
`checkpoint`、本轮新的输出目录 `output_dir` 和宿主下发的本轮新增迭代数 `iterations`。
训练入口从传入的 `checkpoint` 加载策略。若配方分为多个阶段，各阶段的迭代数之和应等于 `iterations`。
具体训练算法和可恢复的训练状态由当前任务的训练配方和权重文件决定。
训练入口负责学习、保存和记录日志，宿主负责创建和关闭仿真应用及原生环境。

训练入口在 `output_dir` 中保存本轮最终权重和配置，并通过 `checkpoint` 返回权重文件路径。
权重文件名和训练日志格式由当前任务的训练配方决定。`params/env.yaml` 记录本轮实际使用的环境配置，
后续回放和续训仍使用固定 P0 的环境基准。`params/agent.yaml` 保存供后续续训读取的训练配置。
返回字典包含以下字段。

| 字段 | 含义 |
| --- | --- |
| `checkpoint` | 本轮最后模型文件的路径，用于登记新策略 |
| `params_dir` | 配置目录路径，必须包含 `env.yaml` 和 `agent.yaml` |
| `parent_checkpoint` | 本轮加载的模型路径 |
| `log_dir` | 本轮日志目录 |
| `iterations`、`num_envs` | 本轮训练量和环境数量 |

模型和配置必须实际保存在提供的 `output_dir` 内，初始实现返回绝对路径；这些
路径用于宿主登记，不直接作为公开响应字段。保留返回约定及配置格式，使后续
训练和 rollout 能加载结果。按传入的 `iterations` 训练，保持每 100 iterations
保存，并在本轮结束时保存最后状态。

训练辅助模块放在 `training/` 内，可通过模块名导入，不依赖工作区的 `reference/`
路径。训练配方可以修改奖励、课程和训练代码，使用本轮候选的物理实现，保持任务目标、
成功判定、最终评价规则、观测与动作约定及控制周期不变。

## finish：提交最终候选和最新策略

在 `ready_to_finish` 阶段提交最后一轮验收的策略及其训练候选：

```bash
python scripts/env.py finish
```

例如，若 P2 是最后一轮验收的策略，且由候选 B 训出，提交的配对就是 P2 和 B。
显式传入 `--candidate-id` 时，编号必须与 `latest_policy_candidate` 一致。
`finish` 只提交已有记录并结束会话。

成功响应通过 `final_candidate` 和 `final_policy_id` 给出最终配对。宿主随后关闭会话并清理资源。

## 预算、时限和失败

目标探测进程启动时消耗一次探测配额，单侧目标探测与双侧探测的计数规则相同。
准备或启动失败且目标进程尚未启动时，探测配额保留。已启动的目标探测失败会关闭会话，
请求响应给出 `reason="target_probe_failed"`。双侧请求若只有源侧失败而目标探测成功，本轮仍进入
`awaiting_train`。已用完探测配额时，仍须完成最后一轮比较、训练和验收，提交时机看 `next_action`。

rollout 的单次请求时限由宿主的 `session.execution_timeout_sec` 指定，
包含准备、等待 GPU、所请求各侧的执行及反馈发布。双侧 rollout 共用
这段时间。

训练和部署验收均无单次请求时限。客户端等待宿主执行和发布结果。

会话总时限由 `session.timeout_sec` 单独控制，覆盖 Agent 启动后的整段工作时间，
包括等待实验的时间。配置了总时限的会话中，训练和验收也受该时限约束。

客户端在响应 `ok=true` 时返回退出码 0；响应失败或通信异常时返回非零退出码。
通信中断不代表实验未执行，也不撤销已经消耗的预算。不要自动重发请求；先尝试
查询 `status` 并检查已发布的反馈，再决定下一步。服务串行处理请求，执行期间
提交的状态查询也可能等待当前请求完成。

保留失败记录，根据已有证据分析原因。超时、进程崩溃或缺少报告本身不能证明是
基础设施故障，不应通过重复执行并丢弃失败结果来替换原始记录。
