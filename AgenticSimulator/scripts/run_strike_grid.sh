#!/usr/bin/env bash
# 从同一份击球任务配置出发，顺序运行五种探测次数和两种训练模式。
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
task_dir=AgenticSimulator/tasks/strike_ball
runs_dir=AgenticSimulator/runs

launcher=(python)
if [[ ${CONDA_DEFAULT_ENV:-} != isaac-sim ]]; then
    conda_bin=${CONDA_EXE:-$(type -P conda || true)}
    conda_bin=${conda_bin:-"$HOME/miniconda3/bin/conda"}
    launcher=("$conda_bin" run --no-capture-output -n isaac-sim python)
fi

mkdir -p -- "$runs_dir"
batch=$(mktemp -d "$runs_dir/$(date +%Y%m%d%H%M)_strike_grid_XXXXXX")
cp -- "$task_dir/task.toml" "$batch/base-task.toml"
# 启动器按 TOML 所在目录解析策略、场景和工作区路径。
config=$(mktemp --suffix=.toml "$task_dir/.strike-grid-XXXXXX")
trap 'rm -f -- "$config"' EXIT

printf '本批结果目录：%s/%s\n' "$PWD" "$batch"
for probes in 1 2 4 8 16; do
    for mode in after_each_probe after_all_probes; do
        awk -v probes="$probes" -v mode="$mode" '
            /^[[:space:]]*\[/ {
                in_session = ($0 ~ /^[[:space:]]*\[session\][[:space:]]*(#.*)?$/)
                if (in_session) {
                    print
                    print "training_schedule = \"" mode "\""
                    print "target_probe_count = " probes
                    found_session = 1
                    next
                }
            }
            in_session && /^[[:space:]]*(training_schedule|target_probe_count)[[:space:]]*=/ { next }
            { print }
            END { if (!found_session) exit 1 }
        ' "$batch/base-task.toml" > "$config"

        run_dir="$batch/$(date +%Y%m%d%H%M)_${mode}_n${probes}"
        printf '启动 %s，探测 %s 次，结果目录 %s\n' "$mode" "$probes" "$run_dir"
        "${launcher[@]}" -m AgenticSimulator.orchestrator --config "$config" --run-dir "$run_dir"
    done
done

printf '10 场实验全部完成：%s/%s\n' "$PWD" "$batch"
