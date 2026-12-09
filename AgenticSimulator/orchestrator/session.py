"""与下游任务解耦的实验会话服务。

本模块负责：
- 接收和分发 Agent 请求；
- 管理请求编号、预算和会话状态；
- 调用通用实验执行接口；
- 保存请求记录，并向 session_runner 发送生命周期事件。

调用链为：main() 创建执行器 → serve() 接收 socket 消息 →
Session.handle() 校验并分发 → executor.execute() 执行具体实验。
会话层只管理通用状态；具体任务、仿真进程和证据导出由执行层负责。
执行层按照宿主指定的信息开放规则生成公开文件和公开结果；本模块负责
转交这些结果，不解释具体实验的传感器字段，也不再次过滤结果内容。

一次请求可以涉及 source、target 两侧，因此“请求次数”和“实验次数”
分别记录。请求被接收时分配编号，每侧进程启动时计数。目标探测在启动时占用一次配额。
train 只涉及 source，每次续训的迭代数来自任务配置，默认使用 4096 个并行环境。
rollout 使用配置中的请求时限；train 和整批 validate 等待完成或报错返回。
会话执行 target_probe_count 轮目标探测和候选比较。按 training_schedule 逐轮续训验收，
或在所有轮次都完成 P0 探测和比较后选择一个候选续训验收。

阅读时可以先记住几个词：
- source 是 Agent 可修改的源仿真器，target 是用于对照的目标环境。
- rollout 是按指定 policy（控制策略）运行实验。
- propose 归档一套源物理。train 按配置从本轮或整场会话的已比较候选中选择一个编号。
- executor 是实际运行实验的对象，本文件通过约定的接口调用它。
- 回调是“传给另一段代码、由它在约定时机调用的函数”，例如 on_start。
- “落盘”就是把当前信息写进文件，避免信息只留在进程内存里。
"""

from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
import json
import math
import os
import secrets
import signal
import socket
import time
import traceback
from pathlib import Path
from typing import Callable, Protocol

from .candidates import CandidateConflict, CandidateLimitReached, CandidateStore
from .config import training_schedule
from .files import append_jsonl, write_json
from .session_client import receive, send


# 此标识属于 AgenticSimulator 的校准会话协议，随 status 返回给客户端。
SESSION_PROTOCOL = "sim-calibration-v1"
DEFAULT_TRAINING_NUM_ENVS = 4096


class RequestError(ValueError):
    """可以直接返回给 Agent 的请求错误。"""


class ExperimentExecutor(Protocol):
    """宿主侧实验调度接口，约定由 worker 模块提供具体实现。

    Protocol 可以理解为一张接口清单：执行器提供 training_state 状态和
    execute/select_candidate/close 方法。此处的省略号不是实验实现，也不会自动运行仿真。

    training_state 由执行器维护，包含 candidate_id、latest_policy_id 和 policies。
    candidate_id 表示训练出最新策略的源候选，首轮策略成功登记前为 None。
    policies 是已成功登记的策略表，其中包含宿主路径；会话层只公开候选编号、
    最新策略编号和完成轮数，不直接向 Agent 返回该表。

    execute() 的约定：

    1. 根据 request 执行 rollout、train 或 validate。validate 在固定目标环境验收
       指定策略；整批完成并成功发布后，target 返回 policy_id 和公开的汇总字段。
    2. 带 candidate_id 的源 rollout 和 train 都从共享候选库读取该编号的快照。
       源侧结果返回实际运行的候选编号和策略编号，供会话核对。
    3. 每侧实验实际开始前，调用一次 on_start(environment)。
       该回调在宿主调度线程中调用。
    4. timeout_sec 为秒数时覆盖整次请求，包括两侧实验及必要的准备工作；
       None 表示不设请求时限。rollout 使用配置值，train 和 validate 使用 None。
    5. 返回或抛出异常前，结束本次请求的 worker，并保存已有证据。
    6. 源侧代码报错、目标 rollout 失败等预期的实验失败应返回结构化结果，
       保留另一侧已有结果及失败证据。源侧可返回完整代码执行诊断，目标侧
       的错误信息按其开放规则处理。执行器自身异常可抛给会话层，由会话层
       私下保存 traceback，并向 Agent 返回通用执行错误。
    7. 源侧允许公开源仿真的完整实验信息和代码执行诊断；目标侧按宿主配置
       指定的范围公开信息，不在会话层限定具体传感器或字段。Agent 请求
       不能扩大目标侧的信息权限。源侧的完整信息不包括宿主凭据、目标私有
       数据等与源仿真实验无关的信息。
    8. adapter 原始输出先写入 private_dir；执行器再按各侧开放规则生成
       public_dir 中的文件及返回值。字段、错误说明和文件引用都须符合该
       侧规则，不能只过滤返回字典而把完整的目标轨迹放进公开目录。

    返回结构：
        {
            "ok": bool,       # 执行状态，不是任务成功或物理相似度
            "results": {
                "source": {...},
                "target": {...},
            },
        }

    results 只包含本次请求涉及的环境。
    results 必须已经是可交给 Agent 的公开结果；会话层将直接转交，不能
    将 adapter 的原始返回值未经公开处理直接作为执行器返回值。
    """

    training_state: dict
    candidates: CandidateStore

    def execute(
        self,
        request: dict,
        *,
        request_id: str,
        private_dir: Path,
        public_dir: Path,
        timeout_sec: float | None,
        on_start: Callable[[str], None],
    ) -> dict:
        """执行请求并返回按源/目标信息开放规则处理后的公开结果。

        private_dir 保存完整原始结果、内部日志和失败证据，仅宿主可见。
        public_dir 位于 Agent 工作区，只保存按开放规则生成的公开文件。
        信息开放规则由宿主提供，不由 request 中的 Agent 输入决定。
        """
        # Protocol 描述结构化接口，不提供实现；实际对象由工厂创建。
        ...

    def select_candidate(self, candidate_id: str) -> bool:
        """记录最终候选；候选不存在时返回 False，不启动新实验。"""
        ...

    def close(self) -> None:
        """停止并清理所属 worker。"""
        ...


class Session:
    """保存单次服务的内存状态，并协调请求、预算和结果落盘。

    serve() 串行调用本对象；执行器的 on_start 回调也在调度线程调用，
    因此这里没有为状态字段加锁。构造时从零初始化，不读取旧状态续跑；
    session-result.json 是状态快照，不是本类自动恢复会话的输入。
    """

    def __init__(
        self,
        cfg: dict,
        run: Path,
        executor: ExperimentExecutor,
        event: Callable[[dict], None],
    ):
        """接收配置、宿主运行目录、执行器和用于通知 runner 的事件函数。"""
        # run 是宿主运行目录；只有其 workspace 子目录对 Agent 开放。
        self.run = Path(run).resolve()
        self.workspace = self.run / "workspace"
        self.executor = executor
        # 生命周期事件通过外层提供的回调交给 runner，不走请求响应 socket。
        self.event = event

        settings = cfg["session"]

        # 此时限用于 rollout，双侧请求共用；train 不使用该时限。
        self.execution_timeout = float(settings["execution_timeout_sec"])
        if (
            not math.isfinite(self.execution_timeout)
            or self.execution_timeout <= 0
        ):
            raise ValueError("execution_timeout_sec must be finite and positive")

        self.used = {"source": 0, "target": 0}
        self.target_probe_count = settings["target_probe_count"]
        self.source_candidates_per_round = settings["source_candidates_per_round"]
        self.training_iterations_per_request = settings["training_iterations_per_request"]
        self.training_schedule = training_schedule(settings)
        self.round_stage = "awaiting_probe"
        self.rounds = []
        self.validations_started = 0
        feedback = cfg.get("experiment", {}).get("target_feedback", {})
        self.validation_fields = feedback.get("validation", {}).get("fields", [])
        # request_index 统计已登记的执行请求，status/finish 不占用编号。
        self.request_index = 0
        # latest 保留最近一次请求；active 仅在该请求尚未正常返回时有值。
        self.latest_request = None
        self.active_request = None
        self.final_candidate = None
        self.final_policy_id = None

        # closed 表示会话是否终止，reason 表示当前阶段或终止原因。
        self.closed = False
        self.reason = "active"
        self.started_at = time.time()

        # 启动即落盘，使还未收到任何请求的会话也有状态记录。
        self.save()

    def next_action(self) -> str | None:
        """返回可以推进会话的动作。比较完成后仍允许额外的源侧回放。"""
        if self.closed:
            return None
        if self.round_stage == "awaiting_train":
            candidates = self.rounds[-1]["candidates"]
            if len(candidates) != self.source_candidates_per_round or any(
                item["source_request_id"] is None for item in candidates.values()
            ):
                return "compare_candidates"
            if self.training_schedule == "after_all_probes" and len(self.rounds) < self.target_probe_count:
                return "target_probe"
            return "train"
        return {
            "awaiting_probe": "target_probe",
            "awaiting_validation": "validate",
            "ready_to_finish": "finish",
        }.get(self.round_stage)

    def status(self) -> dict:
        """返回可序列化的状态快照，不执行实验，也不消耗预算。"""
        probes_used = len(self.rounds)
        training = self.executor.training_state
        return {
            "ok": True,
            "protocol": SESSION_PROTOCOL,
            "closed": self.closed,
            "reason": self.reason,
            "round_stage": self.round_stage,
            "training_schedule": self.training_schedule,
            "next_action": self.next_action(),
            "round_number": probes_used + 1 if self.round_stage == "awaiting_probe" else probes_used,
            "target_probe_count": self.target_probe_count,
            "source_candidates_per_round": self.source_candidates_per_round,
            "target_probes_used": probes_used,
            "target_probes_remaining": self.target_probe_count - probes_used,
            "validations_started": self.validations_started,
            "rounds": deepcopy(self.rounds),
            "latest_policy_id": training["latest_policy_id"],
            "latest_policy_candidate": training["candidate_id"],
            "training_rounds_completed": len(training["policies"]),
            "training_iterations_per_request": self.training_iterations_per_request,
            "training_num_envs_default": DEFAULT_TRAINING_NUM_ENVS,
            "requests_used": self.request_index,
            "experiments_used": dict(self.used),
            "latest_request": self.latest_request,
            "active_request": self.active_request,
            "final_candidate": self.final_candidate,
            "final_policy_id": self.final_policy_id,
        }

    def save(self) -> None:
        """将当前摘要写入宿主目录；逐次请求的证据另行保存。"""
        write_json(
            self.run / "session-result.json",
            {
                **self.status(),
                "started_at": self.started_at,
            },
        )

    @staticmethod
    def episode_id(request: dict) -> int:
        """统一校验回合编号；未指定时使用 0，拒绝布尔值和负数。"""
        value = request.get("episode_id", 0)
        if type(value) is not int or value < 0:
            raise RequestError("episode_id must be a nonnegative integer")
        return value

    def handle(self, request: dict) -> dict:
        """处理业务操作；消息格式解析和错误响应封装由 serve() 完成。"""
        op = request.get("op")

        # 即使已关闭，直接调用本方法仍可查状态；其余操作均拒绝。
        if op == "status":
            return self.status()

        if self.closed:
            raise RequestError("Session is already closed")

        if op == "propose":
            self.require_round_stage("awaiting_train")
            description = request.get("description")
            if not isinstance(description, str) or not description.strip():
                raise RequestError("propose requires a nonempty description")
            payload = {"op": op, "description": description.strip()}
            if "replace" in request:
                replace = request["replace"]
                candidates = self.rounds[-1]["candidates"]
                if not isinstance(replace, str) or replace not in candidates:
                    raise RequestError("replace must name an active candidate from this round")
                candidate = candidates[replace]
                if candidate["source_request_id"] is not None:
                    raise RequestError("A candidate with a valid comparison cannot be replaced")
                if candidate["failed_execution_request_id"] is None:
                    raise RequestError("Replacement requires a source execution error with this round's probe policy")
                payload["replace"] = replace
            return self._execute(payload, [])

        if op == "rollout":
            return self.handle_rollout(request)

        if op == "train":
            return self.handle_train(request)

        if op == "validate":
            return self.handle_validate(request)

        if op == "finish":
            return self.finish(request.get("candidate_id"))

        raise RequestError("Unknown session operation")

    def require_round_stage(self, stage: str) -> None:
        if self.round_stage != stage:
            raise RequestError(f"This operation requires {stage}; current stage: {self.round_stage}")

    def handle_rollout(self, request: dict) -> dict:
        """整理通用请求，不实现 rollout 循环。"""
        environments = request.get("environments")

        # 环境列表必须非空且不重复；保留原顺序交给执行器安排实验。
        if (
            not isinstance(environments, list)
            or not environments
            or any(side not in ("source", "target") for side in environments)
            or len(environments) != len(set(environments))
        ):
            raise RequestError(
                "environments must contain source, target, or both without duplicates"
            )

        # 会话层只校验标识格式，具体 policy 是否存在由执行层判断。
        policy_id = request.get("policy_id", "latest")
        if not isinstance(policy_id, str) or not policy_id:
            raise RequestError("policy_id must be a nonempty string")

        target_probe = "target" in environments
        if target_probe:
            if self.next_action() != "target_probe":
                raise RequestError("Target probe is not available; check status.next_action")
            probe_policy = (
                "default" if self.training_schedule == "after_all_probes"
                else self.executor.training_state["latest_policy_id"]
            )
            if policy_id not in ("latest", probe_policy):
                raise RequestError(f"Target probe must use policy {probe_policy}")
            policy_id = probe_policy

        # 每次请求只确定一次种子，交给执行器用于源、目标两侧。
        # 不使用负数，避免模拟器将其解释为再次随机生成种子。
        if "seed" in request:
            seed = request["seed"]
            if type(seed) is not int or not 0 <= seed < 2**31:
                raise RequestError("seed must be an integer between 0 and 2147483647")
        else:
            seed = secrets.randbelow(2**31)

        # 重新构造 payload，只将本操作约定的字段传给执行器。
        # 例如 environments=["source", "target"] 表示一个请求分别跑两侧，
        # 请求编号只增加一次，两侧进程分别计数。
        payload = {
            "op": "rollout",
            "environments": list(environments),
            "policy_id": policy_id,
            "episode_id": self.episode_id(request),
            "seed": seed,
        }

        if self.round_stage == "awaiting_train" and not target_probe:
            candidate_id = request.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id not in self.rounds[-1]["candidates"]:
                raise RequestError("Source rollout requires a candidate_id registered in this round")
            payload["candidate_id"] = candidate_id
            if policy_id == "latest":
                payload["policy_id"] = self.rounds[-1]["probe_policy_id"]
            elif self.training_schedule == "after_all_probes" and policy_id != "default":
                raise RequestError("Candidate comparison must use the initial policy default")
        elif "candidate_id" in request:
            raise RequestError("Candidate comparison requires awaiting_train and a source-only rollout")

        return self._execute(payload, environments)

    def handle_train(self, request: dict) -> dict:
        """按训练时机检查候选的可选范围，保留候选所属轮次。"""
        self.require_round_stage("awaiting_train")
        candidate_id = request.get("candidate_id")
        action = self.next_action()
        if action == "compare_candidates":
            raise RequestError("Register every required candidate and complete a source rollout for each")
        if action != "train":
            raise RequestError("Complete all target probes and candidate comparisons before training")
        if not isinstance(candidate_id, str):
            raise RequestError("candidate_id must be a string")
        candidate_round = len(self.rounds)
        if self.training_schedule == "after_all_probes":
            for number, record in enumerate(self.rounds, start=1):
                if candidate_id in record["candidates"]:
                    candidate_round = number
                    break
            else:
                raise RequestError("Choose a candidate registered in this session")
        elif candidate_id not in self.rounds[-1]["candidates"]:
            raise RequestError("Choose a candidate registered in this round")
        reason = request.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise RequestError("Explain why the selected candidate best reproduces the target observations")

        num_envs = request.get("num_envs", DEFAULT_TRAINING_NUM_ENVS)
        if type(num_envs) is not int or num_envs < 1:
            raise RequestError("num_envs must be a positive integer")

        # 预算取自任务配置，父策略取自本轮探测记录。
        payload = {
            "op": "train",
            "environments": ["source"],
            "candidate_id": candidate_id,
            "candidate_round": candidate_round,
            "reason": reason.strip(),
            "policy_id": self.rounds[-1]["probe_policy_id"],
            "iterations": self.training_iterations_per_request,
            "num_envs": num_envs,
        }
        return self._execute(payload, ["source"])

    def handle_validate(self, request: dict) -> dict:
        self.require_round_stage("awaiting_validation")
        if set(request) != {"op"}:
            raise RequestError("validate takes no arguments")
        return self._execute({
            "op": "validate",
            "environments": ["target"],
            "policy_id": self.rounds[-1]["policy_id"],
            "episode_id": 0,
            "seed": secrets.randbelow(2**31),
        }, ["target"])

    def _update_round(self, request: dict, response: dict, started: set) -> None:
        """按每侧的真实执行结果推进轮次。执行器已过滤返回给 Agent 的反馈。"""
        op = request["op"]
        results = response.get("results", {})
        request_id = response["request_id"]
        if op == "rollout" and "target" in request["environments"]:
            if "target" in started:
                target = results.get("target", {})
                if target.get("ok") and target.get("policy_id") == request["policy_id"]:
                    self.round_stage = "awaiting_train"
                else:
                    # 已启动的失败探测也占一个名额，剩余名额不足以完成所有轮次。
                    self.round_stage = "incomplete"
                    self.closed = True
                    self.reason = "target_probe_failed"
                    response.update(ok=False, closed=True, reason=self.reason)
            # 双侧请求里的源候选用于基线对照。
            return
        if op == "propose" and response.get("ok"):
            record = self.rounds[-1]
            candidates = record["candidates"]
            new_id = response["candidate_id"]
            if new_id in candidates:
                return
            candidates[new_id] = {
                "description": request["description"],
                "proposal_request_id": request_id,
                "rollout_request_ids": [],
                "source_request_id": None,
                "failed_execution_request_id": None,
            }
            if "replace" in request:
                old_id = request["replace"]
                old = candidates.pop(old_id)
                old["replaced_by"] = new_id
                record["replaced_candidates"][old_id] = old
                candidates[new_id]["replaces"] = old_id
        elif op == "rollout" and self.round_stage == "awaiting_train":
            candidate = self.rounds[-1]["candidates"][request["candidate_id"]]
            candidate["rollout_request_ids"].append(request_id)
            source = results.get("source", {})
            matches_request = (
                "source" in started
                and source.get("candidate_id") == request["candidate_id"]
                and source.get("policy_id") == request["policy_id"]
            )
            comparison_policy = request["policy_id"] == self.rounds[-1]["probe_policy_id"]
            if response.get("ok"):
                if not matches_request or not source.get("ok"):
                    response.update(ok=False, error="invalid_candidate_rollout_result")
                elif comparison_policy:
                    candidate["source_request_id"] = request_id
            elif matches_request and comparison_policy and source.get("ok") is False:
                diagnostic = source.get("diagnostic")
                if isinstance(diagnostic, dict) and diagnostic.get("stage") == "execution":
                    candidate["failed_execution_request_id"] = request_id
                    response["can_replace"] = candidate["source_request_id"] is None
        elif op == "train":
            training = self.executor.training_state
            policy_id = training["latest_policy_id"]
            policy = training["policies"].get(policy_id, {})
            # 登记发生在训练反馈发布前，即使后续发布失败，也要验收已登记的策略。
            if policy.get("request_id") == request_id:
                candidate = policy["candidate_id"]
                candidate_round = request["candidate_round"]
                evidence = self.rounds[candidate_round - 1]["candidates"][candidate]
                self.rounds[-1].update(
                    candidate_round=candidate_round,
                    source_request_id=evidence["source_request_id"],
                    selection_reason=request["reason"],
                    candidate_id=candidate, train_request_id=request_id, policy_id=policy_id,
                )
                self.round_stage = "awaiting_validation"
        elif op == "validate" and response.get("ok"):
            target = results["target"]
            if (
                "target" not in started or not target.get("ok")
                or target.get("policy_id") != request["policy_id"]
                or any(key not in target for key in self.validation_fields)
            ):
                response.update(ok=False, error="invalid_validation_result")
                return
            self.rounds[-1].update(
                validation_request_id=request_id,
                validation={key: target[key] for key in self.validation_fields},
            )
            if len(self.rounds) == self.target_probe_count:
                self.round_stage = "ready_to_finish"
            else:
                self.round_stage = "awaiting_probe"

    def _execute(self, request: dict, environments: list[str]) -> dict:
        """登记请求，执行实验并保存结果。"""
        # 训练按固定迭代数完成，不按墙钟时间截断；runner 与执行器接收同一约定。
        timeout_sec = self.execution_timeout if request["op"] == "rollout" else None

        # 编号至少六位，方便目录排序；一次双侧实验仍然只使用一个编号。
        self.request_index += 1
        request_id = f"{self.request_index:06d}"

        # 私有目录保存原始请求和内部错误，公开目录只保存可交给 Agent 的内容。
        # exist_ok=False 可防止覆盖已有编号的证据；此处没有自动续跑逻辑。
        private_dir = self.run / "requests" / request_id
        public_dir = self.workspace / "observations" / request_id
        private_dir.mkdir(parents=True, exist_ok=False)
        public_dir.mkdir(parents=True, exist_ok=False)

        self.latest_request = request_id
        self.active_request = request_id
        self.reason = "executing"
        # 公开探测种子；验收种子只写入宿主私有请求记录。
        request_details = {
            key: request[key]
            for key in ("op", "candidate_id", "replace", "iterations", "num_envs")
            if key in request
        }
        if request["op"] == "rollout":
            request_details["seed"] = request["seed"]

        # 先保存受理凭据和 running 占位结果，再启动执行器。
        # 若进程中断，磁盘上仍能区分“已受理”与“已正常返回”。
        write_json(private_dir / "request.json", request)
        write_json(
            public_dir / "result.json",
            {
                "request_id": request_id,
                "status": "running",
                **request_details,
            },
        )

        # JSONL 记录时间线，session-result.json 则保存最近的整体状态。
        append_jsonl(
            self.run / "requests.jsonl",
            {
                "event": "accepted",
                "request_id": request_id,
                "op": request["op"],
                "at": time.time(),
            },
        )
        self.save()

        # 本次请求已启动的环境集合，同时用于去重和中断证据记录。
        started = set()

        def on_start(environment: str) -> None:
            """由执行器报告某一侧即将开始；在这里计数并保存启动记录。"""
            # 执行层必须在每侧实验实际开始前调用一次。
            if environment not in environments or environment in started:
                raise RuntimeError("Invalid experiment start notification")

            # 每侧进程启动时记录一次，后续失败也保留计数。
            started.add(environment)
            self.used[environment] += 1
            if environment == "target":
                if request["op"] == "validate":
                    self.validations_started += 1
                else:
                    self.rounds.append({
                        "probe_request_id": request_id,
                        "probe_policy_id": request["policy_id"],
                        "base_candidate_id": self.executor.training_state["candidate_id"],
                        "candidates": {},
                        "replaced_candidates": {},
                    })
                    self.round_stage = "probing"

            append_jsonl(
                self.run / "requests.jsonl",
                {
                    "event": "experiment_started",
                    "request_id": request_id,
                    "environment": environment,
                    "at": time.time(),
                },
            )
            self.save()

        # 提前通知 runner 进入执行阶段；timeout=null 表示执行中但不设请求时限。
        self.event(
            {
                "event": "executing",
                "request_id": request_id,
                "timeout": timeout_sec,
            }
        )

        # 返回工作区相对路径，供 Agent 定位证据，不暴露宿主绝对路径。
        response = {
            "request_id": request_id,
            "observation_dir": str(public_dir.relative_to(self.workspace)),
            **request_details,
        }

        try:
            if request["op"] == "propose":
                record = self.rounds[-1]
                response["candidate_id"] = self.executor.candidates.capture_proposal(
                    self.workspace / "source", request_id=request_id,
                    round_candidate_ids=record["candidates"].keys(),
                    limit=self.source_candidates_per_round,
                    replace=request.get("replace"),
                    replaced_candidate_ids=record["replaced_candidates"].keys(),
                )
                outcome = {"ok": True, "results": {}}
            else:
                outcome = self.executor.execute(
                    request,
                    request_id=request_id,
                    private_dir=private_dir / "execution",
                    public_dir=public_dir,
                    timeout_sec=timeout_sec,
                    on_start=on_start,
                )

            # 要求每个请求环境都有结果，包括结构化的失败结果。
            # 这里只验证外层契约；执行器负责按各侧开放规则处理内部字段和文件。
            # 下方直接转交 results，不再次过滤，也不能直接接入 adapter 原始结果。
            if (
                not isinstance(outcome, dict)
                or type(outcome.get("ok")) is not bool
                or not isinstance(outcome.get("results"), dict)
                or set(outcome["results"]) != set(environments)
            ):
                raise RuntimeError("Invalid experiment executor response")

            response.update(
                # ok 描述实验执行状态；不能据此推断任务达标或两侧物理一致。
                ok=outcome["ok"],
                results=outcome["results"],
            )

        except CandidateLimitReached as exc:
            response.update(ok=False, error="candidate_limit_reached", diagnostic=str(exc))
        except CandidateConflict as exc:
            response.update(ok=False, error="candidate_conflict", diagnostic=str(exc))
        except Exception:
            # 此处处理执行器自身异常或返回值违反接口约定的情况。
            # 预期的实验失败应由执行器返回结构化结果，源侧代码诊断随结果返回。
            # 未处理异常的完整 traceback 只保存到宿主，避免泄露目标配置和内部状态。
            # 已有部分证据由 executor 保留，不自动重跑。
            (private_dir / "executor-error.txt").write_text(
                traceback.format_exc(),
                encoding="utf-8",
            )
            response.update(
                ok=False,
                error="experiment_execution_error",
            )

        except BaseException:
            # 中断也留下记录，不伪造正常完成的结果。
            # KeyboardInterrupt/SystemExit 等继续向外传播，不进入下方
            # returned/idle 流程；active_request 也保留为被中断的请求编号。
            write_json(
                private_dir / "interrupted.json",
                {
                    "request_id": request_id,
                    "status": "interrupted",
                    "started_environments": sorted(started),
                },
            )
            raise

        # 普通成功和已捕获的执行异常都形成最终响应，并覆盖 running 占位。
        # 私有 traceback 不包含在这份公开响应中。
        self._update_round(request, response, started)
        write_json(public_dir / "result.json", response)
        write_json(private_dir / "result.json", response)

        append_jsonl(
            self.run / "requests.jsonl",
            {
                "event": "returned",
                "request_id": request_id,
                "ok": response["ok"],
                "started_environments": sorted(started),
                "at": time.time(),
            },
        )

        # 本次请求已返回不代表整个会话结束，Agent 仍可继续提交或 finish。
        self.active_request = None
        if not self.closed:
            self.reason = "active"
        self.save()

        # execute() 必须保证 worker 已结束、已有证据已保存。
        # 对于两侧请求，只在整个请求完成后发送 idle。
        self.event({"event": "idle", "request_id": request_id})
        return response

    def finish(self, candidate_id: str | None) -> dict:
        """提交最后一轮验收的策略及其训练候选。"""
        self.require_round_stage("ready_to_finish")
        final_round = self.rounds[-1]
        candidate = final_round["candidate_id"]
        if candidate_id is not None and candidate_id != candidate:
            raise RequestError(f"Policy {final_round['policy_id']} was trained with candidate {candidate}")
        if not self.executor.select_candidate(candidate):
            raise RequestError("Unknown source candidate")

        self.final_candidate = candidate
        self.final_policy_id = final_round["policy_id"]
        self.closed = True
        self.reason = "agent_finished"
        self.save()
        return self.status()


def serve(
    cfg: dict,
    run: Path,
    socket_path: Path,
    ready_fd: int,
    executor: ExperimentExecutor,
) -> int:
    """串行处理 Unix socket 请求，通过独立文件描述符报告生命周期。

    每个连接只读取一条请求并发送一条响应。实验执行期间不会接收下一条
    连接；runner 通过事件管道接收 ready/executing/idle/finished 通知。
    返回进程退出码，所有退出路径都尝试清理执行器并保存最终状态。
    """
    run = Path(run).resolve()
    session = None
    exit_code = 0

    def event(value: dict) -> None:
        """把一个生命周期通知编码成一行 JSON，写入 runner 的事件管道。"""
        # ready_fd 是外层传入的可写描述符；一行 JSON 对应一个事件。
        message = (json.dumps(value) + "\n").encode("utf-8")
        os.write(ready_fd, message)

    try:
        session = Session(cfg, run, executor, event)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(socket_path))
            # 限制 socket 文件为所属用户可读写；这里不实现额外认证协议。
            os.chmod(socket_path, 0o600)
            # 8 是待接收连接的队列长度，不表示并行运行八个实验。
            listener.listen(8)
            # 定期结束 accept 等待；无连接时继续循环，不消耗实验预算。
            listener.settimeout(0.5)

            # 仅在状态初始化、绑定及监听均成功后宣布服务可用。
            event({"event": "ready"})

            while not session.closed:
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue

                # 断连不意味着实验没有执行，不能自动重复请求。
                with (
                    connection,
                    contextlib.suppress(
                        BrokenPipeError,
                        ConnectionResetError,
                        TimeoutError,
                    ),
                ):
                    # 只限制 socket 读写等待，不限制 session.handle 内的训练执行时间。
                    connection.settimeout(10)

                    with connection.makefile("rwb") as stream:
                        try:
                            # receive 负责换行 JSON 对象的解析及消息大小限制。
                            request = receive(stream)
                        except (ConnectionError, OSError, ValueError):
                            response = {
                                "ok": False,
                                "error": "invalid_request_message",
                            }
                        else:
                            try:
                                response = session.handle(request)
                            except RequestError as exc:
                                # 可预期的参数或预算错误仅拒绝本条请求。
                                response = {
                                    "ok": False,
                                    "error": str(exc),
                                }

                        # 实验可能已完成而响应发送失败；上方只抑制传输异常，
                        # 不因此撤销计数，也不重新调用 session.handle()。
                        send(stream, response)

    except KeyboardInterrupt:
        # SIGTERM 在 main() 中也转换为该异常，统一走清理和状态保存路径。
        exit_code = 130
        # finish 已落盘后，runner 可以结束服务；保留已确认的终态。
        if session is not None and not session.closed:
            session.closed = True
            session.reason = "interrupted"

    except Exception:
        # 未被识别为请求错误的异常视为服务错误；内部堆栈只写入宿主目录。
        exit_code = 1
        (run / "session-error.txt").write_text(
            traceback.format_exc(),
            encoding="utf-8",
        )
        if session is not None:
            session.closed = True
            session.reason = "service_error"

    finally:
        # 即使 Session 初始化失败，也清理已由 main() 创建的执行器。
        try:
            executor.close()
        except Exception:
            # 清理失败也使进程失败，并覆盖终止原因，保留单独的错误证据。
            exit_code = 1
            (run / "session-cleanup-error.txt").write_text(
                traceback.format_exc(),
                encoding="utf-8",
            )
            if session is not None:
                session.closed = True
                session.reason = "cleanup_error"

        if session is not None:
            session.save()

    if session is not None and session.reason == "target_probe_failed":
        return 1

    # 结束响应已尝试发送，状态已保存，所属 worker 已清理。
    if (
        exit_code == 0
        and session is not None
        and session.reason == "agent_finished"
    ):
        event({"event": "finished"})

    return exit_code


def main(argv=None) -> int:
    """解析宿主参数、创建执行器并启动服务，最后关闭事件管道写端。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--ready-fd", type=int, required=True)
    args = parser.parse_args(argv)

    def interrupt(signum, frame):
        # 转成可捕获异常，使服务有机会停止 worker、记录中断状态。
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)

    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

        # 工厂函数负责按配置创建具体执行器；这条 import 表示预期接入位置，
        # 不代表上面的 Protocol 已经实现了实验。这里不直接执行 Agent 代码。
        from AgenticSimulator.simulators.worker import create_executor

        executor = create_executor(
            cfg=cfg,
            run=args.run_dir.resolve(),
        )

        return serve(
            cfg=cfg,
            run=args.run_dir,
            socket_path=args.socket,
            ready_fd=args.ready_fd,
            executor=executor,
        )
    finally:
        # 描述符由调用方传入，但当前进程负责关闭自己的这一端。
        os.close(args.ready_fd)


if __name__ == "__main__":
    raise SystemExit(main())
