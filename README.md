# Auto PID（真实数据 + LLM 调参）

这个版本不再依赖内置仿真对象，而是围绕**真实数据接入**做自动整定。

满足你的两个要求：
1. 控制对象不是仿真，而是实际采集数据（在线或离线回放）。
2. 引入 LLM 参与参数调节，形成“评估 -> 建议新参数 -> 再评估”的迭代闭环（类似 autoresearch 但更轻量）。

## 核心思路

- `PlantGateway` 抽象真实对象接入：
  - `apply_gains(gains)`：把 PID 参数下发到控制器
  - `run_episode(duration_s)`：执行一次控制并采集样本
- `evaluate_episode()` 统一计算指标：
  - 超调量（overshoot）
  - 震荡次数（error 过零穿越）
  - 上升时间（10% -> 90%）
  - 稳态误差
- `GainsAdvisor` 给出下一组参数：
  - `OpenAICompatibleAdvisor`：通过 LLM API 输出 JSON 参数
  - `RuleBasedAdvisor`：网络不可用时兜底
- `autotune_with_real_data()` 迭代执行，直到达到目标或达到最大轮次。

## 文件说明

- `pid_autotune.py`：主程序与框架实现
- `examples/real_run_sample.csv`：真实采样格式示例（离线回放）

## 运行（离线真实数据回放）

```bash
python pid_autotune.py --data examples/real_run_sample.csv --max-iters 6
```

## 运行（启用 LLM 建议）

```bash
export LLM_API_BASE="https://api.openai.com/v1"
export LLM_API_KEY="<your_key>"
export LLM_MODEL="gpt-4o-mini"
python pid_autotune.py --data examples/real_run_sample.csv --use-llm --max-iters 6
```

> 若 LLM 配置缺失或接口异常，会自动回退到 `RuleBasedAdvisor`，不会中断流程。

## 接入真实设备

你只需按 `PlantGateway` 协议实现一个网关类（如 `OPCUAGateway` / `ModbusGateway` / `PLCGateway`）：

1. 在 `apply_gains()` 中写入控制器的 PID 参数。
2. 在 `run_episode()` 中采集本轮 `t/setpoint/pv` 数据并返回 `List[Sample]`。

这样主流程无需改动，即可把自动整定从 CSV 回放切换到线上设备。
