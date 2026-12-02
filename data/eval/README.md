# 验收数据

本目录只保留复测输入及一份最终批量输出。自动生成的日志、审计、训练样本和对比结果不纳入代码提交。

| 文件 | 用途 |
| --- | --- |
| `campus_public/questions.csv` | 54 道固定问题，包含任务书四例 |
| `campus_public/answers.csv` | 精简代码与资源包在干净目录恢复后的真实批量输出 |
| `campus_public/verified_release.json` | 48 道校园题的人工核对参考，供适配器验证使用 |
| `college_dataset_v3/cases.json` | 按来源内容键标注的检索题，不依赖分块 UUID |
| `incremental/candidates.json` 和 `incremental/delivery_candidates.json` | 两轮候选标注，详见入组结果 |
| `incremental/frozen_diagnostics.json` | 保留首测标注的 8 道历史诊断，FA01、FA02 后转作开发回归 |
| `incremental/dialogues*.json` 和 `incremental/recovery_examples.json` | 多轮开发回归与恢复演示 |

当前项目的验收口径、限制和真实资源上的实测见 [增量实现与验收](../../docs/incremental.md)。

54 题由 48 道校园题加 6 道学分学时计算组成，均已用于开发回归，不是盲测。参考文件的旧运行摘要不作为当前效果声明，当前结果通过验证入口获取。

2026-11-08 的当前推理修复验收见 [当前运行回归记录](../../experiments/planner_lora/results/current_runtime_review.json)：原 53 道正确题保持通过，贷款上限差额题仍拒答。408 项测试及按提交文件清单导出的独立代码测试通过；五道关键题用正式批量入口重新推理并核对引用，91 题执行链对相同模型输入复用已验证输出。具体方法和源码/资源哈希见该记录。下文及 `production.json` 的原始批量成绩保留为旧发布版历史记录。

随附输出为 53/54，任务书四例通过，贷款上限差额题拒答。实测从代码包与离线资源包解压出的干净目录运行，基础模型为 49/54，开启 LoRA 后为 53/54，无原正确题退步，无错误数值输出，推理期间网络访问尝试为 0。核对摘要为 `experiments/planner_lora/results/production.json`，记录运行源码、配置及资源哈希。

```powershell
python scripts/batch_answer.py --input data/eval/campus_public/questions.csv --output results.csv
python experiments/planner_lora/verify_production.py --output .tmp/verification
```

第二个命令使用正式批量入口分别关闭、开启 LoRA，检查数值、单位、来源和网络调用，输出两份 CSV 和 `comparison_summary.json`。参考答案与指定数据库绑定；更换资料或改变数据库 ID 后需重新核对。文字答案与参考不同时，脚本标记为待复核。

检索题集用于两份数据库的四模式对照：

```powershell
python scripts/compare_college_retrieval.py --baseline-config baseline.json --candidate-config config/settings.json --cases data/eval/college_dataset_v3/cases.json --output .tmp/retrieval_comparison
```

两份配置必须指定不同数据库和索引，使用相同嵌入及重排模型。报告按题目来源分组显示来源命中率及 MRR；来源命中不等于答案正确。
