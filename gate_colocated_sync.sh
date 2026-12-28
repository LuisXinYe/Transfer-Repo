#!/usr/bin/env bash
# RedRSI-RL 门禁：agent-lightning 共卡同步档（单机 16 die）
#
# 用法（由 RedRSI 调用，不手跑）：
#   redrsi-rl run ... --gate /path/to/gate_colocated_sync.sh
#
# RedRSI 的调用约定（evaluation/gate_runner.py）：
#   $1 = 候选 worktree 的绝对路径
#   $2 = rung：smoke | probe | full
#   环境变量 REDRSI_RUNG / REDRSI_RUN_DIR 同义，$2 优先
# 本脚本的出参：
#   stdout 打一行 GATE_METRIC {json}
#   退出码 0 = 接受，1 = 拒绝
#
# 手动跑一次（调试用）：
#   REDRSI_RUN_DIR=/tmp/gate_dbg ./gate_colocated_sync.sh /path/to/worktree smoke
#
# ── 跑之前必须做的一件事 ───────────────────────────────────────────────────
# 种子 commit 上 examples/chartqa/config_mapping.json 的 trainer.nnodes 必须已经是 1。
# 不要让这个脚本去改它：worktree 是从种子 commit 拉的，脚本改了就会进 git diff，
# 污染智能体的改动归因；跑完还原又会覆盖掉智能体对这个文件的合法修改。
# 正确做法是在种子 commit 上就改好并提交：
#   sed -i 's/"nnodes": 2/"nnodes": 1/' examples/chartqa/config_mapping.json
# 不改的话 smoke_single_node.sh 自己会在配置核对那步拦下来（16 × 2 = 32 对不上 16）。
# ──────────────────────────────────────────────────────────────────────────

set -uo pipefail

CANDIDATE="${1:-$PWD}"
RUNG="${2:-${REDRSI_RUNG:-full}}"

# 每张 die 的吞吐 = perf/throughput ÷ 16。单机档 16 张 die 全给训练。
DIES="${GATE_DIES:-16}"

# rung 分档：步数决定一次门禁的墙钟时间。smoke 只判崩没崩，不报吞吐
# （2 步的吞吐噪声太大，共卡档 gen 本身就散到 60.7–115.7 s/1e6 token）。
case "$RUNG" in
  smoke) STEPS="${GATE_STEPS_SMOKE:-2}"  ;;
  probe) STEPS="${GATE_STEPS_PROBE:-5}"  ;;
  full)  STEPS="${GATE_STEPS_FULL:-15}"  ;;
  *)     STEPS="${GATE_STEPS_FULL:-15}"  ;;
esac

STATE_DIR="${REDRSI_RUN_DIR:-${RSI_RUN_DIR:-/tmp/redrsi_gate_colocated}}"
mkdir -p "$STATE_DIR" || true
BASE_JSON="$STATE_DIR/baseline_colocated_sync.json"
LOG_DIR="$STATE_DIR/logs/$(date +%Y%m%d-%H%M%S)-${RUNG}-$$"
mkdir -p "$LOG_DIR" || true

emit_fail() {
  printf 'GATE_METRIC {"smoke_ok":false,"parity_ok":false,"accepted":false,"reason":"%s"}\n' "$1"
  exit 1
}

[[ -d "$CANDIDATE" ]] || emit_fail "candidate worktree not found: $CANDIDATE"
cd "$CANDIDATE" || emit_fail "cannot cd into candidate"

SMOKE_SH="scripts/colocated/smoke_single_node.sh"
[[ -x "$SMOKE_SH" ]] || emit_fail "missing $SMOKE_SH in candidate"

echo "[gate] candidate=$CANDIDATE rung=$RUNG steps=$STEPS dies=$DIES" >&2
echo "[gate] logs=$LOG_DIR" >&2

# SMOKE_YES=1 是非交互必需：脚本发现已有 Ray 集群占着 NPU 时会停下来等人确认。
# LOG_DIR 必须显式给，否则它按时间戳自己建一个，这里就找不到 steps.log。
SMOKE_YES=1 LOG_DIR="$LOG_DIR" timeout "${GATE_TIMEOUT_S:-14400}" \
  "./$SMOKE_SH" "$STEPS" >"$LOG_DIR/gate_stdout.log" 2>&1
RC=$?

STEPS_LOG="$LOG_DIR/steps.log"
ALGO_LOG="$LOG_DIR/algo.log"

python3 - "$STEPS_LOG" "$ALGO_LOG" "$RC" "$BASE_JSON" "$RUNG" "$STEPS" "$DIES" <<'PY'
import json, os, re, sys
from pathlib import Path

steps_log, algo_log, rc_s, base_s, rung, want_steps_s, dies_s = sys.argv[1:8]
rc = int(rc_s)
want_steps = int(want_steps_s)
dies = float(dies_s)
base_path = Path(base_s)

text = ""
for p in (Path(steps_log), Path(algo_log)):
    if p.is_file():
        text = p.read_text(encoding="utf-8", errors="replace")
        if text.strip():
            break

# verl 的指标行：`step:3 - global_seqlen/min:72818.0 - ... - perf/throughput:264.6 - ...`
throughputs = [float(m) for m in re.findall(r"perf/throughput:([0-9.]+)", text)]
# 埋点行：`[BENCH-BASELINE] step=3 total_train_step=101.82s, timing={...}`
step_times = [float(m) for m in re.findall(r"total_train_step=([0-9.]+)s", text)]
# 完成的步数以指标行为准（filter_steps.sh 自己也是这么数的）
n_steps = len(re.findall(r"(?:^|\s)step:[0-9]+ - global_seqlen/", text, re.M))

# 奖励/损失曲线：字段名在不同配置下会变，所以动态抓，按 step 对齐
curves = {}
for line in text.splitlines():
    m_st = re.search(r"(?:^|\s)step:([0-9]+) - ", line)
    if not m_st:
        continue
    st = int(m_st.group(1))
    for k, v in re.findall(r"([a-zA-Z0-9_/]*(?:reward|loss)[a-zA-Z0-9_/]*):(-?[0-9.]+)", line):
        curves.setdefault(k, {})[st] = float(v)

nan_seen = bool(re.search(r"\b(nan|inf)\b", text, re.I) and
                re.search(r"(loss|grad|reward)[^\n]*\b(nan|inf)\b", text, re.I))

smoke_ok = (rc == 0) and (not nan_seen) and (n_steps >= want_steps)

# 吞吐取后 3 点平均，和 RedRSI 自带 auto-gate 一致；再除以 die 数，统一成 tok/s/die
tail = throughputs[-3:] if throughputs else []
tok_per_s_die = (sum(tail) / len(tail) / dies) if tail else 0.0
step_time_s = (sum(step_times[-3:]) / len(step_times[-3:])) if step_times else 0.0

speedup = 1.0 if smoke_ok else 0.0
max_abs_err = 0.0
parity_ok = smoke_ok

# smoke 档只判崩没崩：2 步的吞吐读数没有意义，共卡档 gen 的跑间散度本来就有 13%
if smoke_ok and rung != "smoke":
    if not base_path.is_file():
        base_path.write_text(json.dumps({
            "tok_per_s_die": tok_per_s_die,
            "step_time_s": step_time_s,
            "curves": {k: sorted(v.items()) for k, v in curves.items()},
            "note": "首跑自动写入。要用多跑中位数请手工覆盖 tok_per_s_die 后把本行删掉。",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        base = json.loads(base_path.read_text(encoding="utf-8"))
        b_tok = float(base.get("tok_per_s_die") or 0.0)
        b_st = float(base.get("step_time_s") or 0.0)
        if b_tok > 0 and tok_per_s_die > 0:
            speedup = round(tok_per_s_die / b_tok, 4)
        elif b_st > 0 and step_time_s > 0:
            speedup = round(b_st / step_time_s, 4)

        b_curves = {k: {int(s): float(x) for s, x in v} for k, v in (base.get("curves") or {}).items()}
        loss_diffs, reward_regressions = [], []
        for k, cur in curves.items():
            if k not in b_curves:
                continue
            for st, v in cur.items():
                if st not in b_curves[k]:
                    continue
                bv = b_curves[k][st]
                if "reward" in k:
                    reward_regressions.append(max(0.0, bv - v))   # 奖励变高永不判负
                else:
                    loss_diffs.append(abs(v - bv))
        tol_loss = float(os.environ.get("GATE_TOL_LOSS", "0.05"))
        tol_reward = max(tol_loss, 0.15)
        errs = loss_diffs + reward_regressions
        if errs:
            max_abs_err = round(max(errs), 6)
            parity_ok = ((max(loss_diffs) <= tol_loss) if loss_diffs else True) and \
                        ((max(reward_regressions) <= tol_reward) if reward_regressions else True)

accepted = bool(smoke_ok and parity_ok)

out = {
    "smoke_ok": smoke_ok,
    "parity_ok": parity_ok,
    "accepted": accepted,
    "rung": rung,
    "steps_done": n_steps,
    "steps_wanted": want_steps,
}
if smoke_ok:
    if tok_per_s_die > 0:
        out["tokens_per_s"] = round(tok_per_s_die, 2)   # RedRSI 认的字段名
        out["tok_per_s_die"] = round(tok_per_s_die, 2)  # 给人看的同一个数
    if step_time_s > 0:
        out["step_time_s"] = round(step_time_s, 3)
    if rung != "smoke":
        out["speedup"] = speedup
        out["max_abs_err"] = max_abs_err
if not smoke_ok:
    out["reason"] = ("nan_or_inf" if nan_seen else
                     f"exit={rc}" if rc != 0 else
                     f"only {n_steps}/{want_steps} steps")

print("GATE_METRIC " + json.dumps(out, ensure_ascii=False))
raise SystemExit(0 if accepted else 1)
PY
