"""基于真实数据 + LLM 建议的 PID 自动整定框架。

设计目标：
1) 控制对象来自真实数据接入（在线采集或历史实验记录），不是内置仿真对象。
2) 调参策略可接入 LLM（类 autoresearch 的迭代评估-建议闭环）。
3) 目标是尽量满足：低超调、低震荡、短上升时间。

运行示例（使用本地 CSV 回放真实采样数据）：
    python pid_autotune.py --data examples/real_run_sample.csv --max-iters 6

若配置了 OpenAI 兼容接口，可启用 LLM：
    export LLM_API_BASE="https://api.openai.com/v1"
    export LLM_API_KEY="..."
    export LLM_MODEL="gpt-4o-mini"
    python pid_autotune.py --data examples/real_run_sample.csv --use-llm
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import List, Protocol, Sequence


@dataclass
class PIDGains:
    kp: float
    ki: float
    kd: float


@dataclass
class Sample:
    t: float
    setpoint: float
    pv: float


@dataclass
class TuningTarget:
    max_overshoot: float = 0.03
    max_oscillation_count: int = 1
    max_rise_time: float = 1.2


@dataclass
class ScoreWeights:
    overshoot: float = 200.0
    oscillation: float = 120.0
    rise_time: float = 20.0
    steady_error: float = 80.0


@dataclass
class EpisodeMetrics:
    overshoot: float
    oscillation_count: int
    rise_time: float
    steady_state_error: float
    score: float


@dataclass
class IterationRecord:
    iteration: int
    gains: PIDGains
    metrics: EpisodeMetrics


class PlantGateway(Protocol):
    """真实控制对象接入层。

    你可以在工业现场实现：
    - apply_gains: 将 PID 参数写入 PLC/控制器
    - run_episode: 让系统执行一次阶跃并采集数据
    """

    def apply_gains(self, gains: PIDGains) -> None:
        ...

    def run_episode(self, duration_s: float) -> List[Sample]:
        ...


class CSVReplayGateway:
    """基于真实实验 CSV 的回放网关（离线调参与复盘用）。

    CSV 字段要求：
    - t: 时间（秒）
    - setpoint: 设定值
    - pv: 过程变量

    说明：
    - 这是“真实数据接入”模式的一种：对历史实验数据做自动评估与调参策略验证。
    - 在生产环境应替换为 PLC/OPC-UA/Modbus 等在线采集网关。
    """

    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path
        self.last_gains: PIDGains | None = None

    def apply_gains(self, gains: PIDGains) -> None:
        self.last_gains = gains

    def run_episode(self, duration_s: float) -> List[Sample]:
        samples: List[Sample] = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = float(row["t"])
                if t > duration_s:
                    break
                samples.append(
                    Sample(t=t, setpoint=float(row["setpoint"]), pv=float(row["pv"]))
                )
        if not samples:
            raise ValueError("未读取到有效样本，请检查 CSV 数据")
        return samples


def evaluate_episode(samples: Sequence[Sample], weights: ScoreWeights) -> EpisodeMetrics:
    setpoint = samples[-1].setpoint
    pvs = [s.pv for s in samples]

    overshoot = max(0.0, max(pvs) - setpoint)

    low, high = 0.1 * setpoint, 0.9 * setpoint
    t_low = None
    t_high = None
    for s in samples:
        if t_low is None and s.pv >= low:
            t_low = s.t
        if t_high is None and s.pv >= high:
            t_high = s.t
            break
    rise_time = (t_high - t_low) if (t_low is not None and t_high is not None) else samples[-1].t

    error_signs: List[int] = []
    for s in samples:
        e = s.setpoint - s.pv
        if abs(e) < 1e-4:
            error_signs.append(0)
        elif e > 0:
            error_signs.append(1)
        else:
            error_signs.append(-1)

    oscillation_count = 0
    prev_sign = 0
    for sign in error_signs:
        if sign == 0:
            continue
        if prev_sign != 0 and sign != prev_sign:
            oscillation_count += 1
        prev_sign = sign

    tail_size = max(1, int(len(samples) * 0.1))
    tail = samples[-tail_size:]
    steady_state_error = abs(sum(s.setpoint - s.pv for s in tail) / len(tail))

    score = (
        weights.overshoot * overshoot
        + weights.oscillation * oscillation_count
        + weights.rise_time * rise_time
        + weights.steady_error * steady_state_error
    )

    return EpisodeMetrics(
        overshoot=overshoot,
        oscillation_count=oscillation_count,
        rise_time=rise_time,
        steady_state_error=steady_state_error,
        score=score,
    )


def target_satisfied(metrics: EpisodeMetrics, target: TuningTarget) -> bool:
    return (
        metrics.overshoot <= target.max_overshoot
        and metrics.oscillation_count <= target.max_oscillation_count
        and metrics.rise_time <= target.max_rise_time
    )


class GainsAdvisor(Protocol):
    def suggest(self, current: PIDGains, history: Sequence[IterationRecord], target: TuningTarget) -> PIDGains:
        ...


class RuleBasedAdvisor:
    """无网络时的保底策略：根据指标做方向性调整。"""

    def __init__(self, step_kp: float = 0.08, step_ki: float = 0.03, step_kd: float = 0.01) -> None:
        self.step_kp = step_kp
        self.step_ki = step_ki
        self.step_kd = step_kd

    def suggest(self, current: PIDGains, history: Sequence[IterationRecord], target: TuningTarget) -> PIDGains:
        if not history:
            return current

        last = history[-1].metrics
        kp, ki, kd = current.kp, current.ki, current.kd

        if last.overshoot > target.max_overshoot or last.oscillation_count > target.max_oscillation_count:
            kp *= (1.0 - self.step_kp)
            ki *= (1.0 - self.step_ki)
            kd *= (1.0 + self.step_kd)
        elif last.rise_time > target.max_rise_time:
            kp *= (1.0 + self.step_kp)
            ki *= (1.0 + self.step_ki)
        else:
            ki *= 1.02

        return PIDGains(kp=max(0.0, kp), ki=max(0.0, ki), kd=max(0.0, kd))


class OpenAICompatibleAdvisor:
    """使用 OpenAI 兼容 Chat Completions 接口给出下一个 PID 参数建议。"""

    def __init__(self, api_base: str, api_key: str, model: str, timeout_s: float = 30.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.fallback = RuleBasedAdvisor()

    def suggest(self, current: PIDGains, history: Sequence[IterationRecord], target: TuningTarget) -> PIDGains:
        prompt = {
            "task": "给出下一组 PID 参数以最小化超调、震荡和上升时间",
            "constraints": {
                "kp>=0": True,
                "ki>=0": True,
                "kd>=0": True,
                "avoid_large_jump": "single step change <= 25% preferred",
            },
            "target": asdict(target),
            "current_gains": asdict(current),
            "history": [
                {
                    "iteration": r.iteration,
                    "gains": asdict(r.gains),
                    "metrics": asdict(r.metrics),
                }
                for r in history[-8:]
            ],
            "output_schema": {"kp": "float", "ki": "float", "kd": "float"},
            "output_rule": "只输出 JSON，不要包含 markdown",
        }

        body = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": "你是工业控制 PID 调参助手。"},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }

        req = urllib.request.Request(
            url=f"{self.api_base}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            maybe = json.loads(content)
            return PIDGains(
                kp=max(0.0, float(maybe["kp"])),
                ki=max(0.0, float(maybe["ki"])),
                kd=max(0.0, float(maybe["kd"])),
            )
        except (KeyError, ValueError, TypeError, json.JSONDecodeError, urllib.error.URLError):
            return self.fallback.suggest(current, history, target)


def autotune_with_real_data(
    gateway: PlantGateway,
    advisor: GainsAdvisor,
    initial_gains: PIDGains,
    target: TuningTarget,
    weights: ScoreWeights,
    max_iters: int = 12,
    episode_duration_s: float = 8.0,
) -> List[IterationRecord]:
    history: List[IterationRecord] = []
    current = initial_gains

    for idx in range(1, max_iters + 1):
        gateway.apply_gains(current)
        samples = gateway.run_episode(episode_duration_s)
        metrics = evaluate_episode(samples, weights)

        record = IterationRecord(iteration=idx, gains=current, metrics=metrics)
        history.append(record)

        if target_satisfied(metrics, target):
            break

        current = advisor.suggest(current=current, history=history, target=target)

    return history


def build_advisor(use_llm: bool) -> GainsAdvisor:
    if not use_llm:
        return RuleBasedAdvisor()

    api_base = os.getenv("LLM_API_BASE", "")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "")

    if api_base and api_key and model:
        return OpenAICompatibleAdvisor(api_base=api_base, api_key=api_key, model=model)

    return RuleBasedAdvisor()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于真实数据和 LLM 的 PID 自动整定")
    parser.add_argument("--data", required=True, help="真实采样 CSV 文件路径")
    parser.add_argument("--use-llm", action="store_true", help="启用 LLM 调参建议（需环境变量）")
    parser.add_argument("--max-iters", type=int, default=10, help="最大迭代次数")
    parser.add_argument("--duration", type=float, default=8.0, help="每轮评估时长（秒）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    gateway = CSVReplayGateway(args.data)
    advisor = build_advisor(args.use_llm)

    target = TuningTarget(max_overshoot=0.03, max_oscillation_count=1, max_rise_time=1.2)
    weights = ScoreWeights()
    initial = PIDGains(kp=0.6, ki=0.1, kd=0.02)

    history = autotune_with_real_data(
        gateway=gateway,
        advisor=advisor,
        initial_gains=initial,
        target=target,
        weights=weights,
        max_iters=args.max_iters,
        episode_duration_s=args.duration,
    )

    best = min(history, key=lambda r: r.metrics.score)
    print("=== 自动整定结束（真实数据闭环）===")
    print(f"迭代次数: {len(history)}")
    print(f"最佳 PID => Kp={best.gains.kp:.4f}, Ki={best.gains.ki:.4f}, Kd={best.gains.kd:.4f}")
    print(
        "最佳指标 => "
        f"overshoot={best.metrics.overshoot:.4f}, "
        f"oscillation={best.metrics.oscillation_count}, "
        f"rise_time={best.metrics.rise_time:.4f}s, "
        f"steady_error={best.metrics.steady_state_error:.5f}, "
        f"score={best.metrics.score:.4f}"
    )


if __name__ == "__main__":
    main()
