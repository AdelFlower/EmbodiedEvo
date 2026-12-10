"""宿主实验执行器：候选、GPU、子进程和源/目标反馈发布。

由 session.py 调用 create_executor(cfg=..., run=...)。本模块只依赖标准库
和 orchestrator 工具，不导入 Isaac Sim 或任务 adapter。

cfg 来自 task.toml 经配置加载器解析后生成的运行快照。本模块直接使用
cfg["experiment"] 中的 adapter、GPU、policy、回合、源/目标物理和反馈设置，
不再读取第二份实验配置文件。
cfg["config_dir"] 是原 task.toml 所在目录，由加载器自动记录。policy 文件、
target.physics 和可选 gpu_lock_dir 等宿主路径以此为基准，不以运行快照目录
或当前工作目录为基准。source.physics 则相对于本次源候选目录。
源/目标 rollout 和源训练的 env_config_path 均固定使用 policies.default 的
params/env.yaml，checkpoint 和 agent.yaml 则来自所选策略。源侧在固定基础上
应用候选物理，训练时另执行当前 training 配方，不从上一轮 env.yaml 重复叠加校准。
目标侧应用固定 target.physics；省略时直接使用该基础环境。validate 在一个目标进程内
加载本轮策略并完成整批验收，按 target_feedback.validation 发布汇总。
默认用当前 session 进程的 sys.executable 启动仿真，因此应在具备 Isaac Sim
依赖的 Python 环境中启动 session。仅需独立仿真解释器时才配置可选的 python
路径；不依赖固定的机器目录、Conda 环境名称或 PATH 中的 python 命令。

子进程接口（source.py / target.py）：
    python -m AgenticSimulator.simulators.source|target --run-dir RUN --job JOB
子进程先等待 stdin 的一行 start，再初始化模拟器及执行实验；EOF 表示取消。
宿主创建进程成功后登记 on_start，再发送 start，创建进程失败不扣实验预算。
JOB 只含本侧配置、adapter、回合描述、设备、output_dir 和 report_path。
source 另外收到独立的 source_dir；train 还收到 training_dir、training、
iterations 和 num_envs（默认 4096）。源 rollout 指定 candidate_id 时使用对应归档的独立运行副本，
省略该字段时归档当前工作区的 source/ 并运行，可用于基线对照。
每轮 train 使用请求指定的已归档物理候选，从最新策略续训。rollout 的 policy_id=latest 表示
最新策略，default 仍表示原始 P0，新策略编号为 p000001、p000002 等。
训练代码使用独立 CandidateStore 归档；training-state.json 保存候选、策略链
和最新策略位置，仅记录当前会话，不提供跨会话恢复。
session 传入 timeout_sec=None 时，等待 GPU、执行和反馈发布均不设请求时限；
训练和部署验收使用此模式。训练报告写出后单独限制退出等待时间。rollout 使用传入的有限时限。
子进程将 adapter 输出写入 output_dir，向 report_path 写入：
    {"ok": true, "result": <adapter 返回字典>}
预期实验失败使用 ok=false，可在 error 中保存诊断，已有 result 仍保留。
result.artifacts 是嵌套的路径字典，所有文件路径相对于 output_dir。
退出码、日志和 report 同时保存；缺失报告、超时或崩溃不自动归因为基础设施故障。

第一版顺序执行两侧。候选捕获依赖客户端串行提交：请求期间不得在后台改写
source 或 training，尚未接入容器冻结。子进程配置分侧传递，但普通宿主进程
本身不是文件访问隔离；源入口执行 Agent 代码前仍需落实目标私有数据访问边界。
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from AgenticSimulator.orchestrator.candidates import CandidateStore
from AgenticSimulator.orchestrator.files import write_json
from AgenticSimulator.orchestrator.resources import GpuSlots
from AgenticSimulator.orchestrator.session_runner import stop_process


IMPORT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_SHUTDOWN_GRACE_SEC = 60
SOURCE_RESULT_FIELDS = (
    "op", "candidate_id", "training_candidate_id", "policy_id", "parent_policy_id",
    "latest_policy_id", "returncode", "diagnostic",
)


def create_executor(*, cfg: dict, run: Path):
    """session.py 的工厂入口，不启动模拟器。"""
    return ExperimentExecutor(cfg, run)


class ExperimentExecutor:
    def __init__(self, cfg: dict, run: Path):
        self.run = Path(run).resolve()
        self.workspace = self.run / "workspace"
        self.settings = cfg["experiment"]
        self.adapter = self.settings["adapter"]
        self.base = Path(cfg["config_dir"]).resolve()
        python_path = self.settings.get("python")
        self.python = self._path(python_path) if python_path is not None else Path(sys.executable)
        self.candidates = CandidateStore(self.run / "candidates")
        self.training_candidates = CandidateStore(self.run / "training-candidates")
        self.training_state = {
            "candidate_id": None,
            "latest_policy_id": "default",
            "policies": {},
        }
        lock_dir = self.settings.get("gpu_lock_dir")
        self.slots = GpuSlots(
            self.settings["gpus"], self.settings.get("per_gpu", 1),
            directory=self._path(lock_dir) if lock_dir is not None else None,
        )
        feedback = self.settings["target_feedback"]
        self.target_feedback = {"rollout": feedback, "validate": feedback["validation"]}
        for op, rules in self.target_feedback.items():
            for name in ("fields", "artifacts"):
                values = rules.get(name, [])
                if not isinstance(values, list) or not all(isinstance(key, str) for key in values):
                    raise ValueError(f"Target {op} feedback {name} must be a list of strings")
            if "artifacts" in rules.get("fields", []):
                raise ValueError(f"Declare target {op} files in the artifacts list")
        self.process = None
        self.lease = None

    def _path(self, value) -> Path:
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.base / path).resolve()

    def _policy(self, policy_id: str) -> dict:
        """解析原始策略或本会话训练产生的策略，不把登记信息传给 adapter。"""
        if policy_id in self.training_state["policies"]:
            record = self.training_state["policies"][policy_id]
            return {key: record[key] for key in ("checkpoint", "params_dir")}
        policy = copy.deepcopy(self.settings["policies"][policy_id])
        for name in ("checkpoint", "params_dir"):
            if name in policy:
                policy[name] = str(self._path(policy[name]))
        return policy

    def execute(
        self, request: dict, *, request_id: str, private_dir: Path,
        public_dir: Path, timeout_sec: float | None, on_start,
    ) -> dict:
        """有时限的请求共用截止时间，None 表示不限时；保留各侧实验结果。"""
        deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
        private_dir = Path(private_dir)
        private_dir.mkdir(parents=True, exist_ok=False)
        jobs = self._prepare_request(request, request_id, private_dir)
        results = {}
        for side, job in jobs.items():
            side_private = private_dir / side
            if "preparation_error" in job:
                result = {"ok": False, "error": "preparation_failed",
                          "diagnostic": job["preparation_error"], "result": {}}
            else:
                result = self._run_one(side, job, side_private, deadline, on_start)
            result["op"] = job["op"]
            for key in ("candidate_id", "training_candidate_id", "policy_id"):
                if key in job:
                    result[key] = job[key]
            if job["op"] == "train":
                result["parent_policy_id"] = result.pop("policy_id", None)
                if result["ok"]:
                    try:
                        result["policy_id"] = self._register_policy(job, result["result"])
                    except (KeyError, TypeError, OSError, ValueError):
                        result.update(
                            ok=False, error="policy_registration_failed",
                            diagnostic=traceback.format_exc(),
                        )
            if side == "source":
                result["latest_policy_id"] = self.training_state["latest_policy_id"]
            write_json(side_private / "execution.json", result)
            try:
                results[side] = self._publish_result(
                    side, result, side_private, Path(public_dir) / side, deadline,
                )
            except (OSError, ValueError, TimeoutError) as exc:
                # 发布失败也保留实验原始结果，不重跑模拟器。
                detail = traceback.format_exc()
                (side_private / "publication-error.txt").write_text(detail, encoding="utf-8")
                published = {"ok": False, "error": "publication_failed"}
                if side == "source":
                    for key in SOURCE_RESULT_FIELDS:
                        if key in result:
                            published[key] = result[key]
                    published["diagnostic"] = str(exc)
                elif "policy_id" in result:
                    published["policy_id"] = result["policy_id"]
                results[side] = published
            write_json(Path(public_dir) / side / "result.json", results[side])
        return {"ok": all(item["ok"] for item in results.values()), "results": results}

    def _prepare_request(self, request, request_id, private_dir):
        """解析宿主配置，固定源代码；每侧只收到自己需要的配置。"""
        op = request["op"]
        if op not in ("rollout", "train", "validate"):
            raise ValueError(f"Unsupported experiment operation: {op}")
        sides = ["source"] if op == "train" else request["environments"]
        policy_id = request.get("policy_id", "latest")
        if op == "validate":
            if sides != ["target"]:
                raise ValueError("Deployment validation requires the target environment")
            if not isinstance(policy_id, str) or not policy_id or policy_id == "latest":
                raise ValueError("Deployment validation requires an explicit policy_id")
        elif op == "train" or policy_id == "latest":
            policy_id = self.training_state["latest_policy_id"]
        jobs = {}
        for side in sides:
            directory = private_dir / side
            directory.mkdir()
            job = {"op": op, "environment": side, "request_id": request_id}
            jobs[side] = job
            try:
                policy = self._policy(policy_id)
                settings = self.settings[side]
                adapter_config = {**settings.get("adapter_config", {}), **policy}
                if op in ("train", "validate"):
                    adapter_config["record_video"] = False
                # 两侧均从固定基准搭建环境，避免将上一轮已校准的配置再次应用物理改动。
                # 训练奖励和课程由当前 training 配方设置，策略与算法配置仍使用所选版本。
                baseline_policy = self._policy("default")
                baseline_params = Path(baseline_policy.get(
                    "params_dir", Path(baseline_policy["checkpoint"]).parent / "params",
                ))
                adapter_config["env_config_path"] = str(baseline_params / "env.yaml")
                job.update(
                    adapter=self.adapter, adapter_config=adapter_config,
                    policy_id=policy_id,
                    output_dir=str(directory / "output"),
                    report_path=str(directory / "report.json"),
                )
                if op == "train":
                    if request.get("policy_id", "latest") not in ("latest", policy_id):
                        raise ValueError("Training must continue from the latest policy")
                    iterations = request["iterations"]
                    num_envs = request.get("num_envs", 4096)
                    if type(iterations) is not int or iterations < 1:
                        raise ValueError("iterations must be a positive integer")
                    if type(num_envs) is not int or num_envs < 1:
                        raise ValueError("num_envs must be a positive integer")
                    job.update(iterations=iterations, num_envs=num_envs)
                else:
                    episode_id = request["episode_id"]
                    episode = copy.deepcopy(self.settings["episodes"][episode_id])
                    episode["episode_id"] = episode_id
                    # 双侧探测共用种子；验收使用 session 指定的批次起始种子。
                    episode["seed"] = request["seed"]
                    job["episode"] = episode

                if side == "source":
                    if op == "rollout" and "candidate_id" not in request:
                        candidate = self.candidates.capture(
                            self.workspace / "source", request_id=request_id,
                        )
                        candidate_id = candidate["candidate_id"]
                    else:
                        candidate_id = request["candidate_id"]
                    job["candidate_id"] = candidate_id
                    source = directory / "source"
                    shutil.copytree(self.candidates.source_path(candidate_id), source)
                    job["source_dir"] = str(source)
                    physics = (source / settings["physics"]).resolve()
                    if not physics.is_relative_to(source.resolve()):
                        raise ValueError("Source physics must stay inside the candidate")
                    job["physics"] = str(physics)
                else:
                    physics = settings.get("physics")
                    job["physics"] = str(self._path(physics)) if physics is not None else None

                if op == "train":
                    training = self.training_candidates.capture(
                        self.workspace / "training", request_id=request_id,
                    )
                    job["training_candidate_id"] = training["candidate_id"]
                    training_dir = directory / "training"
                    shutil.copytree(
                        self.training_candidates.source_path(training["candidate_id"]),
                        training_dir,
                    )
                    job["training_dir"] = str(training_dir)
                    job["training"] = self.settings.get("training", {}).get("entry", "train.py")
            except (KeyError, IndexError, OSError, ValueError):
                job["preparation_error"] = traceback.format_exc()
                (directory / "preparation-error.txt").write_text(
                    job["preparation_error"], encoding="utf-8",
                )
        return jobs

    def _register_policy(self, job: dict, raw: dict) -> str:
        """登记成功训练的最后 checkpoint；保存登记后才推进最新策略。"""
        output = Path(job["output_dir"]).resolve()
        checkpoint = (output / raw["checkpoint"]).resolve()
        params = (output / raw["params_dir"]).resolve()
        for path in (checkpoint, params / "env.yaml", params / "agent.yaml"):
            path = path.resolve()
            if not path.is_relative_to(output) or not path.is_file():
                raise ValueError("Policy files must exist inside the training output directory")

        policies = self.training_state["policies"]
        policy_id = f"p{len(policies) + 1:06d}"
        if policy_id in self.settings["policies"]:
            raise ValueError(f"Trained policy ID conflicts with a configured policy: {policy_id}")
        record = {
            "checkpoint": str(checkpoint),
            "params_dir": str(params),
            "parent_policy_id": job["policy_id"],
            "candidate_id": job["candidate_id"],
            "training_candidate_id": job["training_candidate_id"],
            "request_id": job["request_id"],
            "iterations": job["iterations"],
            "num_envs": job["num_envs"],
        }
        state = {
            **self.training_state,
            "candidate_id": job["candidate_id"],
            "latest_policy_id": policy_id,
            "policies": {**policies, policy_id: record},
        }
        write_json(self.run / "training-state.json", state)
        self.training_state = state
        return policy_id

    def _wait_for_exit(self, job, report_path, deadline):
        """返回 (退出码, 超时原因)。只在训练报告出现后启动关闭倒计时。"""
        timeout_error = "request_timeout"
        if job["op"] == "train":
            # 报告在本次请求的独立目录内原子写入。训练期间同时关注进程提前退出。
            while not report_path.is_file():
                remaining = None if deadline is None else deadline - time.monotonic()
                interval = 1 if remaining is None else max(0.0, min(1, remaining))
                try:
                    return self.process.wait(timeout=interval), None
                except subprocess.TimeoutExpired:
                    if deadline is not None and time.monotonic() >= deadline:
                        return None, timeout_error
            shutdown_deadline = time.monotonic() + TRAINING_SHUTDOWN_GRACE_SEC
            if deadline is None or shutdown_deadline <= deadline:
                deadline = shutdown_deadline
                timeout_error = "shutdown_timeout"

        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            return self.process.wait(timeout=remaining), None
        except subprocess.TimeoutExpired:
            return None, timeout_error

    def _run_one(self, environment, job, private_dir, deadline, on_start):
        """等待资源并运行一侧；进程停止后才能释放 GPU 槽位。"""
        result = {"ok": False, "result": {}}
        try:
            while self.lease is None:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return {**result, "error": "request_timeout"}
                self.lease = self.slots.acquire()
                if self.lease is None:
                    time.sleep(0.2 if remaining is None else min(0.2, remaining))

            job["adapter_config"]["device"] = "cuda:0"
            job["gpu"] = self.lease.gpu
            job_path = private_dir / "job.json"
            write_json(job_path, job)
            env = os.environ.copy()
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = self.lease.gpu
            command = [
                str(self.python), "-u", "-m",
                f"AgenticSimulator.simulators.{environment}",
                "--run-dir", str(self.run), "--job", str(job_path),
            ]
            if deadline is not None and time.monotonic() >= deadline:
                return {**result, "error": "request_timeout"}
            with (
                (private_dir / "stdout.log").open("w", encoding="utf-8") as stdout,
                (private_dir / "stderr.log").open("w", encoding="utf-8") as stderr,
            ):
                try:
                    self.process = subprocess.Popen(
                        command, cwd=IMPORT_ROOT, env=env,
                        stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                        start_new_session=True,
                    )
                except OSError as exc:
                    return {**result, "error": "launch_failed", "diagnostic": str(exc)}
                # 子进程等待 start，先登记实验开始，再允许它初始化和执行。
                # 解释器已启动后的初始化失败同样保留预算；不自动重试。
                on_start(environment)
                try:
                    self.process.stdin.write(b"start\n")
                    self.process.stdin.flush()
                except BrokenPipeError:
                    # 子进程可能在接收 start 前已报错退出，下面仍收集退出码与日志。
                    pass
                finally:
                    try:
                        self.process.stdin.close()
                    except BrokenPipeError:
                        pass
                report_path = Path(job["report_path"])
                returncode, timeout_error = self._wait_for_exit(job, report_path, deadline)
                if timeout_error:
                    return {**result, "error": timeout_error}

            result["returncode"] = returncode
            if not report_path.is_file():
                return {**result, "error": "missing_report"}
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if (not isinstance(report, dict) or type(report.get("ok")) is not bool
                        or not isinstance(report.get("result", {}), dict)):
                    raise ValueError("Expected {ok: bool, result: object}")
            except (ValueError, UnicodeError) as exc:
                return {**result, "error": "invalid_report", "diagnostic": str(exc)}
            result["result"] = report.get("result", {})
            result["ok"] = returncode == 0 and report["ok"]
            if not result["ok"]:
                result["error"] = "process_failed" if returncode else "experiment_failed"
                result["diagnostic"] = report.get("error")
            return result
        finally:
            self._stop_active()

    def _publish_result(self, environment, result, private_dir, public_dir, deadline):
        """先选公开内容再复制文件；目标侧不复制完整报告、轨迹或日志。"""
        public_dir.mkdir(parents=True, exist_ok=False)
        raw = result.get("result", {})
        training = result.get("op") == "train"
        if environment == "source":
            private_fields = {"artifacts"}
            if training:
                private_fields.update(("checkpoint", "parent_checkpoint", "params_dir", "log_dir"))
            published = {key: value for key, value in raw.items() if key not in private_fields}
            for key in SOURCE_RESULT_FIELDS:
                if key in result:
                    published[key] = result[key]
        else:
            feedback = self.target_feedback[result["op"]]
            fields = feedback.get("fields", [])
            if result["op"] == "validate":
                if not result["ok"]:
                    # 失败的批次只发布执行状态；原始报告和部分回合留在宿主。
                    raw = {}
                elif any(key not in raw for key in fields):
                    raise ValueError("Deployment validation report is missing configured summary fields")
            published = {
                key: raw[key] for key in fields if key in raw
            }
            if "policy_id" in result:
                published["policy_id"] = result["policy_id"]
        published["ok"] = result["ok"]
        if not result["ok"]:
            # 这里只公开执行器自己的错误码，不透传目标进程 error/traceback。
            published["error"] = result["error"]

        artifacts = {}
        output = (private_dir / "output").resolve()

        def publish_files(tree, destination, prefix=()):
            if not isinstance(tree, dict):
                raise ValueError("Artifacts must be a dictionary of relative file paths")
            for key, value in tree.items():
                parts = (*prefix, key)
                if isinstance(value, dict):
                    child = {}
                    publish_files(value, child, parts)
                    if child:
                        destination[key] = child
                    continue
                if environment == "target" and ".".join(parts) not in feedback.get("artifacts", []):
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Request deadline reached while publishing artifacts")
                if not isinstance(value, str):
                    raise ValueError("Artifact path must be a string")
                path = (output / value).resolve()
                if not path.is_relative_to(output) or not path.is_file():
                    raise ValueError("Artifact must be a file inside the experiment output directory")
                # 使用输出目录内的相对路径，不用 manifest 的字段名拼文件系统路径。
                destination_path = public_dir / "artifacts" / path.relative_to(output)
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination_path)
                destination[key] = str(destination_path.relative_to(self.workspace))

        files = raw.get("artifacts", {})
        if training:
            # 模型留在宿主；公开配置和原始 TensorBoard 日志供 Agent 分析。
            files = {
                "params": {
                    name: f"params/{name}.yaml" for name in ("env", "agent")
                    if (output / "params" / f"{name}.yaml").is_file()
                },
                "tensorboard": {
                    str(index): str(path.relative_to(output))
                    for index, path in enumerate(sorted(output.rglob("events.out.tfevents.*")))
                    if path.is_file()
                },
            }
        publish_files(files, artifacts)
        if environment == "source":
            logs = {}
            for name in ("stdout.log", "stderr.log", "preparation-error.txt"):
                path = private_dir / name
                if path.is_file():
                    shutil.copyfile(path, public_dir / name)
                    logs[name] = str((public_dir / name).relative_to(self.workspace))
            published["logs"] = logs
        published["artifacts"] = artifacts
        return published

    def select_candidate(self, candidate_id: str) -> bool:
        latest_policy_candidate = self.training_state["candidate_id"]
        if latest_policy_candidate is not None and candidate_id != latest_policy_candidate:
            return False
        return self.candidates.select(candidate_id)

    def _stop_active(self) -> None:
        """复用进程组清理；停止失败时保留句柄及槽位供 close 再次清理。"""
        if self.process is not None:
            try:
                stop_process(self.process)
            finally:
                # on_start 抛出异常时，start 尚未发送，仍须关闭父进程持有的管道。
                if self.process.stdin is not None and not self.process.stdin.closed:
                    self.process.stdin.close()
            self.process = None
        self.slots.release(self.lease)
        self.lease = None

    def close(self) -> None:
        self._stop_active()
