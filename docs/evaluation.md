# 评测方法

## 评测集

`eval/cases.json` 含 50 条需求：normal 20 / boundary 14 / ambiguity 8 / adversarial 8。
每条带 `expected_case_points`（期望用例要点）与 `golden_source`（基线用例来源）。

## 指标

| 指标 | 说明 |
| --- | --- |
| 工具选择正确率 | Agent 实际调用的工具集合与期望是否一致 |
| schema 合规率 | 输出能否通过 Pydantic 模型校验 |
| 自动召回率 | 生成用例覆盖期望要点的比例（措辞代理，会漏匹配） |
| judge 均分 | LLM-as-judge 按 rubric 打出的归一化总分 |

## LLM-as-judge

`eval/judge_llm.py` 用 5 维 rubric 打分：覆盖度、准确性、结构、可执行性、安全。
模型对每条用例的五个维度给出裁决与理由，**总分由确定性公式计算**：

```python
overall_0_2 = round(max(0.0, 2.0 * coverage - penalties), 3)
```

模型维度只作解释，不直接进总分——避免模型「打人情分」。

## 校准

`eval/calibrate_judge.py` 把 judge 分数与评审锚点（`eval/review_anchors.json`）对比，
输出 Pearson / Spearman / MAE 与报告。注意：仓库内置锚点由 Agent 自评产生，
**不是真人反馈**；真人分数到位后应替换该文件并重新校准，本报告不得被解读为真人试用结论。

## 一键回归

```bash
python eval/regression.py --version v2 --mode live --judge-mode live --baseline v1
```

流程：生成 → judge → 校准 → 版本快照 → 涨跌对比。版本产物落在 `eval/artifacts/regressions/<version>/`。
除了均值指标，脚本还做**逐条分数对比**（阈值 ±0.15），能抓出被均值稀释的单条回退。

## 口径提醒

不同版本的对比必须口径一致：生成模式（live / offline）与 judge 模式（live / mock）要对齐。
10 条 offline + mock judge 与 50 条 live + live judge 的结果不可直接比较。
