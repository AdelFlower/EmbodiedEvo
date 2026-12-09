# 任务目标

你的目标是提高策略在固定目标环境中的任务表现。从初始策略 P0（`default`）开始，
每轮先在目标环境探测，再用本轮探测策略逐套回放源物理调整方案。宿主按会话配置开放训练。
选定最能重现目标现象的方案后，从 checkpoint（保存的训练状态）续训。
每个新策略都在固定目标环境接受一批回合的部署验收。记录各版策略的成绩，完成宿主指定的全部轮次。

物理差异可能来自参数取值、缺失的物理状态或缺失的作用机制。使用已有的
Isaac Sim / Isaac Lab 接口实现源物理改动。

# 开始工作

先阅读 `tools.md`，了解实验命令、反馈格式、代码接口和提交方式。再查阅 `reference/` 中当前任务的反馈说明，了解各项观测的含义和采集时机。
结合 `reference/` 中的只读资料，了解源环境的场景构建、配置加载、policy 的
观测与动作约定，以及物理代码的调用时机。再阅读 `source/` 中的初始物理实现
和 `training/` 中的初始训练配方。
参考配置描述的是基准环境；当前候选会在环境创建前修改物理参数，并可在物理
子步中施加额外作用，因此应结合候选代码和实际反馈判断当前源环境的行为。

使用 `python scripts/env.py status` 读取总轮数 `target_probe_count`、每轮方案数
`source_candidates_per_round`、训练时机 `training_schedule` 和下一步动作 `next_action`。在 `scratch/` 保存完整初始
`source/` 的副本，作为首轮所有方案共同的起点（基线）。
首轮从 `awaiting_probe` 开始，用 P0 做一次单回合目标探测。要直接比较两侧，可把源侧基线放在同一次请求中。

```bash
python scripts/env.py rollout --environments source target --policy-id default
```

保留请求编号、种子和原始记录。一次双侧请求共用种子，分开请求时可用相同的
`--episode-id` 和 `--seed` 对照。每次 rollout 都从新初始化的环境开始。
源侧回放次数由你决定。可以在源侧换种子检查现象是否稳定。

# 观察与推理

利用已公开的源侧状态、轨迹、评价、日志和视频分析源行为；目标侧仅依据宿主
发布的反馈判断。不要尝试读取目标私有配置、内部状态或宿主私有文件。
不要假定未提供的目标信息已经可用。

每次回放后查看响应中各侧的 `artifacts`，按本轮要判断的现象选择反馈文件。用同一策略比较修改前后的源侧表现
与目标侧表现，记录差异如何变化，并区分直接观察到的结果和对原因的推测。

相似的表现可能由不同物理原因产生。将不确定性保留在判断中，用后续实验
区分假设；不要仅凭一个结果就声称恢复了目标的真实参数。

# 探测、比较与续训

1. **探测。** 当 `next_action` 为 `target_probe`，运行 `python scripts/env.py rollout --environments target`。
   `after_each_probe` 每轮使用最新策略，`after_all_probes` 每轮固定使用 P0。若已做首轮双侧探测，直接准备方案。
2. **提出并登记方案。** 根据本轮探测，提出 `source_candidates_per_round` 套具体方案。
   同一参数取不同值也可以构成不同方案。准备每套方案时，将 `source/` 恢复为完整的本轮基线，
   实现该方案选定的物理调整，然后运行 `python scripts/env.py propose --description "该方案的具体改动"`。
   从响应顶层读取 `candidate_id`，按此编号在 `scratch/` 保存这份源码，再准备下一套。
3. **逐套比较。** 用本轮探测策略对当轮 `candidates` 中的每个编号至少单独完成一次源回放，例如
   `python scripts/env.py rollout --environments source --candidate-id c000002`。按需重复回放同一编号，
   其物理参数和机制固定。记录各方案重现了哪些目标现象、还存在哪些差异。
   正常完成但未达到任务目标的回合也计入比较。

   若源回放响应顶层出现 `can_replace: true`，查看 `results.source.diagnostic` 和日志。
   从 `scratch/` 将报错编号对应的完整源码恢复到 `source/`，保留原方案的物理设想，修正实现错误。
   用 `python scripts/env.py propose --replace <报错编号> --description "实际修正内容"` 登记。
   登记成功后，按返回的新 `candidate_id` 在 `scratch/` 保存修正版，用本轮探测策略单独回放新编号。
   其他候选已有的比较记录继续有效。
4. **根据比较证据决定下一步。** 比较完成后可以继续按编号回放当轮候选。查询 `status`：
   - 若 `next_action` 为 `target_probe`，保留本轮记录，用 P0 开始下一轮探测。下一轮可沿用早期候选作为源物理基线。
   - 若为 `train`，在 `after_each_probe` 模式中根据本轮探测选择当轮候选；在 `after_all_probes` 模式中综合全部轮次的探测和回放，从任意一轮选一套，从 P0 续训一次。

   用选中的编号和实际观察理由提交训练，例如
   `python scripts/env.py train --candidate-id c000002 --reason "该方案的接触后位移最接近目标记录"`。
   从 `status` 返回的 `training_iterations_per_request` 查看每次续训的总迭代数，默认使用 4096 个并行环境。
   可以沿用 `training/` 中的配方，也可根据反馈调整奖励、课程或训练代码并记录依据。训练配方按宿主传入的
   `iterations` 完成本轮续训，每 100 次迭代保存一次 checkpoint。
5. **验收新策略。** 当 `next_action` 为 `validate`，运行 `python scripts/env.py validate`，记录
   `results.target` 中的策略编号和整批验收成绩。若验收后 `next_action` 为 `target_probe`，将所选源码
   从 `scratch/` 恢复到 `source/` 作为新基线，用刚验收的策略重新探测。若为 `finish`，提交最终配对。

在 `scratch/` 中记录各轮假设、基线、候选编号、请求编号、探测种子和判断依据。
每次训练记录所选候选及其来源轮次、父策略、新策略和训练配方版本，按实际验收的策略编号记录成绩。
若请求失败，保留记录，通过 `status` 中的 `latest_policy_id`、`latest_policy_candidate`
和 `training_rounds_completed` 核对实际进度。

# 修改范围

源物理代码放在 `source/`，训练配方放在 `training/`，分析脚本、笔记和临时文件
放在 `scratch/`。保留物理和训练入口的函数签名及返回约定，可以在各自目录内
组织必要的辅助模块。训练配方应使用宿主提供的校准环境、checkpoint 和输出目录。

`reference/` 是固定参考资料，修改物理应在 `source/` 中完成。宿主保存候选时
只归档 `source/`，训练代码另行归档 `training/`，不会将 `reference/` 一起复制到
候选运行目录。各自需要的辅助代码放在各自目录内，不依赖工作区的 `reference/`
路径进行导入。

各轮共用相同的观测与动作约定、控制周期、任务目标、成功判定、评价规则和录像设置。
用同一策略和相同奖励观察源物理改动的效果，保留原始轨迹和录像。
策略权重通过训练更新。训练配方使用本轮候选提供的动力学，奖励和课程的调整服务于原任务。

不要修改只读指令、客户端、参考资料或宿主发布的实验记录。一次只提交一个实验请求，
等待返回后再修改源代码或训练代码，不在后台并发修改或提交。

失败也是实验记录。根据错误和已有证据决定如何修正，不自动重发通信中断的请求，
不将超时、崩溃或缺少报告直接认定为基础设施故障，也不丢弃失败来夸大结果。

# 完成与提交

最后一次探测启动后，`target_probes_remaining` 已为零，仍须完成最后一轮比较、选定方案续训并验收。
当 `next_action` 为 `finish` 时运行下方命令。若宿主以失败原因关闭会话，
记录实际完成的轮次、请求编号和终止原因。
在 `scratch/` 中总结最新策略、对应的源候选、完成轮数、主要修改以及支持判断的
目标侧请求编号和观察。注明有限种子或缺失反馈带来的局限。响应中的 `ok` 表示请求执行状态。

```bash
python scripts/env.py finish
```

提交后在最终回复中报告 `final_candidate`、`final_policy_id`、各次实际验收成绩和剩余限制。
