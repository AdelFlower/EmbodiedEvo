"""源仿真校准与策略续训会话的命令行客户端，只依赖 Python 标准库。

在 Agent 工作区中调用，socket 地址由 runner 注入环境变量。
本文件只发送请求并打印宿主返回的 JSON；源候选保存、仿真执行、训练和反馈发布
由宿主负责。请求期间应等待返回，再修改 source/ 或 training/ 中的代码。
"""

from __future__ import annotations

import argparse
import json
import os
import socket


MAX_MESSAGE = 16 * 1024 * 1024


def receive(stream):
    """读取以换行结束的一条 JSON 响应，不把残缺消息当作完成。"""
    line = stream.readline(MAX_MESSAGE + 1)
    if not line or len(line) > MAX_MESSAGE or not line.endswith(b"\n"):
        raise ConnectionError(
            "Incomplete session response; execution may have happened. "
            "Do not retry automatically. Query status before choosing the next action."
        )
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def send(stream, value):
    """发送一条 JSON 请求，保持与 session 的消息格式一致。"""
    data = json.dumps(value, ensure_ascii=True).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE:
        raise ValueError("Session message exceeds 16 MiB")
    stream.write(data)
    stream.flush()


def request(payload, *, socket_path=None):
    """连接宿主 session，发送一次请求并等待响应，不自动重试。"""
    address = socket_path or os.environ.get("AGENTICSIMULATOR_SOCKET")
    if not address:
        raise RuntimeError(
            "AGENTICSIMULATOR_SOCKET is not set; run inside an initialized workspace"
        )
    # 断连不表示实验被撤销；重试可能再次执行并消耗预算。
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(address)
        with connection.makefile("rwb") as stream:
            send(stream, payload)
            return receive(stream)


def main(argv=None):
    """解析命令；服务返回 ok=true 时退出码为 0，否则为 1。"""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "status", help="查询训练模式、下一步动作、探测进度和验收结果",
        description=(
            "training_schedule 给出训练模式，next_action 指示下一步可推进会话的动作。"
            "target_probes_remaining 是剩余目标探测次数。"
            "source_candidates_per_round 给出每轮须比较的方案数。rounds 记录候选、回放、选择理由和验收汇总。"
        ),
    )

    propose = sub.add_parser("propose", help="在本轮目标探测后登记工作区 source/ 的固定版本")
    propose.add_argument("--description", required=True, help="说明方案相对于本轮基线的改动，或本次修正的实现错误")
    propose.add_argument(
        "--replace", metavar="CANDIDATE_ID",
        help="源回放返回 can_replace=true 时，指定报错的候选编号，沿用其名额登记修正版",
    )

    rollout = sub.add_parser(
        "rollout", help="用指定策略回放源环境或探测固定目标环境",
        description=(
            "在 awaiting_train 阶段，单独回放 source 时须指定本轮已登记候选，次数不限。"
            "next_action 为 target_probe 时可做目标探测，可同时回放工作区的源侧基线。"
        ),
    )
    rollout.add_argument(
        "--environments", nargs="+", choices=("source", "target"), required=True,
        help="要执行的环境，可填写 source target；每侧最多出现一次",
    )
    rollout.add_argument(
        "--candidate-id", help="在 awaiting_train 回放源环境时使用 propose 返回的编号",
    )
    rollout.add_argument(
        "--policy-id", default="latest",
        help="默认 latest。统一续训模式用 P0（default）探测和比较候选，逐轮续训模式用本轮策略",
    )
    rollout.add_argument("--episode-id", type=int, default=0, help="宿主配置中的回合编号，从 0 开始")
    rollout.add_argument(
        "--seed", type=int,
        help="指定随机种子以复现初始条件；省略时由宿主生成，两侧共用同一种子",
    )

    train = sub.add_parser(
        "train", help="在 next_action 为 train 时选定一个源候选续训",
        description=(
            "使用 training/ 中的配方续训，可沿用原配方或按需修改。"
            "从最新 checkpoint 续训，每 100 次迭代保存一次。"
            "运行 python scripts/env.py status 查看本次续训预算 training_iterations_per_request。"
            "新策略登记后调用 validate 进行部署验收。"
        ),
    )
    train.add_argument(
        "--candidate-id", required=True,
        help="逐轮续训选当轮编号，统一续训可选任意一轮已完成比较的编号",
    )
    train.add_argument("--reason", required=True, help="根据目标探测和源回放说明选择理由，统一续训时综合各轮证据")
    train.add_argument(
        "--num-envs", type=int,
        help="并行环境数量；省略时使用宿主默认值 4096",
    )

    sub.add_parser(
        "validate", help="在固定目标环境验收本轮新策略",
        description="在 awaiting_validation 阶段执行。宿主选择本轮策略和验收种子，返回整批汇总。",
    )

    finish = sub.add_parser("finish", help="在 ready_to_finish 阶段提交最后一轮验收的策略及源候选")
    finish.add_argument(
        "--candidate-id",
        help="可选。显式传入时须与训练出最后一轮验收策略的候选编号一致",
    )

    args = parser.parse_args(argv)
    payload = {"op": args.command}
    if args.command == "propose":
        payload["description"] = args.description
        if args.replace is not None:
            payload["replace"] = args.replace
    elif args.command == "rollout":
        payload.update(
            environments=args.environments,
            policy_id=args.policy_id,
            episode_id=args.episode_id,
        )
        if args.seed is not None:
            payload["seed"] = args.seed
        if args.candidate_id is not None:
            payload["candidate_id"] = args.candidate_id
    elif args.command == "train":
        payload["candidate_id"] = args.candidate_id
        payload["reason"] = args.reason
        if args.num_envs is not None:
            payload["num_envs"] = args.num_envs
    elif args.command == "finish" and args.candidate_id is not None:
        payload["candidate_id"] = args.candidate_id

    try:
        result = request(payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok", False) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
