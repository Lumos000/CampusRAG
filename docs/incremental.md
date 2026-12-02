# CampusRAG 增量实现与验收

## 评测口径

| 记录 | 用途与范围 |
| --- | --- |
| 54 道校园题、23 轮多轮问答及同源补表示例 | 开发回归与演示，用于核对既有回答、引用和计算 |
| 初始 40 道候选、补充 12 道候选、历史 8 道诊断 | 诊断与入组选题。两种恢复分组在补充批次均无合格样本。历史缺失题 FA01、FA02 后来用于修复，计入开发回归 |
| 自动化测试、Chromium、MCP 快照及干净目录启动 | 功能验证 |
| NumPy / FAISS 基准、跨文档 token 和模型调用记录 | 真实资源上的实测，结论适用于记录的硬件、配置和题目 |

带 `.tmp/` 的运行日志均由复测命令在本地生成。仓库保留标注、基准输入和复现入口。

## 技术架构

```mermaid
flowchart LR
    Entry["CLI · 批量 CSV · 本机 Web/API"] --> Scope["问题范围与会话指代"]
    Scope --> Search["BM25 + Dense + RRF + 重排"]
    Search --> Check["可选证据检查和一次补检"]
    Search -->|兼容模式| Text
    Search -->|兼容模式| Numeric
    Check --> Text["按来源构建原文上下文"]
    Check --> Numeric["正文事实或表格计划"]
    Numeric --> Validate["结构化执行器校验与计算"]
    Text --> Reply["带引用的回答及执行摘要"]
    Validate --> Reply
    MCP["MCP stdio"] --> Snap["受约束检索与不可变快照"]
    Snap --> Validate
```

SQLite 存储资料及会话记录。会话解析只使用用户已提交的问题。年份改变后重新检索，上一轮助手答案不参与检索范围或数值绑定。FAISS 和 NumPy 共用候选过滤规则。可执行的数值来自已核验的正文事实、表格或问题明示的常数。

两对象差额题可以在已检索文档内补齐同源表格。两个对象必须在同一列中分别匹配，并能在同一指标列取到唯一数值。候选表数值一致且执行器通过校验时，直接执行两次查值和一次减法。执行摘要的 `table_completion` 记录文档、表格和分块 ID。本地补表发生在数值规划前，无需增加模型调用或检索轮数。

## 启动

在装有本地模型、数据库、索引和 LoRA 的 Python 3.11 环境中，从仓库根目录运行。

```powershell
python -m pip install -e ".[lora,api]"
python scripts/check_offline.py
python -m campus_rag.api
```

以上是原始兼容模式。增强演示仍使用 NumPy，开启规则补检并保留原上下文和模型调用上限。

```powershell
python -c "import json; from pathlib import Path; p=Path('.tmp'); p.mkdir(exist_ok=True); c=json.loads(Path('config/settings.json').read_text(encoding='utf-8')); c['agentic_retrieval']=True; (p/'settings.demo.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')"
python -m campus_rag.api --config .tmp/settings.demo.json
```

浏览器打开 [本地问答页](http://127.0.0.1:8000/)。选择「独立问答」或新建会话。会话数据库默认是 `.tmp/campus-rag-runtime.db`，保留最近三轮，重启后可继续使用。删除会话会同时删除该会话的历史和执行记录。服务固定监听回环地址，单 worker，推理与会话写操作串行，忙碌时返回 HTTP 409。

API 的 `POST /v1/ask` 接受 `question` 和可选 `session_id`。响应中的 `status` 为 `answered` 或 `refused`，计算结果的 Decimal 字段为字符串。执行异常返回 HTTP 500 和请求 ID。页面可展开原文、计算步骤和执行摘要。其他路由包括会话 CRUD、`GET /v1/runs/{request_id}` 和 `GET /health`。

```powershell
$session = Invoke-RestMethod -Method Post http://127.0.0.1:8000/v1/sessions
$body = @{ question = '图书馆《入馆须知》对拍照有什么要求？'; session_id = $session.id } | ConvertTo-Json
$reply = Invoke-RestMethod -Method Post http://127.0.0.1:8000/v1/ask -ContentType 'application/json; charset=utf-8' -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/v1/runs/$($reply.request_id)"
```

### 检索开关

复制 `config/settings.json` 到自选路径，再修改副本。入口通过 `--config` 读取该副本，配置中的相对资源路径从项目根目录解析。

| 设置 | 默认值 | 启用方式 |
| --- | --- | --- |
| `dense_backend` | `numpy` | 安装 `python -m pip install -e ".[faiss]"`，执行 `python scripts/build_index.py --faiss-only`，把副本的值改为 `faiss`，用 `python scripts/check_offline.py --config <配置副本>` 核验 |
| `agentic_retrieval` | `false` | 副本改为 `true`，再用 `python -m campus_rag.api --config <配置副本>` 启动 |
| `agent_model_control` | `false` | 可在受控补检开启时启用。规则先执行，模型仅能给出受限动作 |

单独验证 FAISS 时，从资源包的现有向量生成派生索引，再验证独立配置副本。

```powershell
python -m pip install -e ".[lora,faiss]"
python scripts/build_index.py --faiss-only
python -c "import json; from pathlib import Path; p=Path('.tmp'); p.mkdir(exist_ok=True); c=json.loads(Path('config/settings.json').read_text(encoding='utf-8')); c['dense_backend']='faiss'; (p/'settings.faiss.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')"
python scripts/check_offline.py --config .tmp/settings.faiss.json
```

补检发生在首次规划之前，最多两轮检索和三次 Qwen 调用。改写可移除已识别的通用开场语，或把显式标注的「检索问题」区块提前并保留「答复格式」区块。合并后按问题区重排，范围、回答和数值校验仍依据原问题。对明确指定但首轮遗漏的来源，扩展检索可聚焦于原范围内的遗漏来源。会话先用规则解析明确的单一指代，遇到歧义时请求用户补充。继承的显式用户条件会记录来源轮次。

### MCP

使用 `python -m pip install -e ".[mcp]"` 安装独立服务和客户端依赖。Server 从项目根目录可直接运行 `python -m campus_rag.mcp_server`。它通过 stdin/stdout 收发 MCP 消息，适合由客户端启动。在 MCP 宿主中配置以下 stdio 命令，Python 用已安装项目扩展的解释器绝对路径。

```text
<python.exe> -m campus_rag.mcp_server --config <settings.json>
```

先调用 `search_knowledge` 获取 `context_id` 和可见证据，再调用 `get_evidence` 与 `calculate`。服务默认以 CPU 运行 BGE 与重排器。快照最多 16 份，计算绑定原问题、原始证据、事实和 Schema。进程重启、快照移除或绑定资源变化后，旧 ID 会报错。独立 Client 使用官方 Python SDK 启动自己的 Server 子进程，运行前无需启动 Web 或 Server。

```powershell
python scripts/check_mcp.py --check-resource-change --output .tmp/campus-final/mcp-offline.json
```

## 复测

如需运行全量自动化测试和所有可选模块的复现命令，先安装项目的测试及运行扩展。

```powershell
python -m pip install -e ".[dev,lora,api,mcp,faiss]"
python -m pytest -q
python scripts/batch_answer.py --input data/eval/campus_public/questions.csv --output .tmp/campus-final/answers.csv --audit-output .tmp/campus-final/audit.json
python scripts/evaluate_retrieval.py --output .tmp/campus-final/retrieval.json
python scripts/benchmark_dense.py --threads 1 --repeats 2 --output .tmp/campus-final/faiss-benchmark.json
python scripts/benchmark_incremental.py --backend faiss --case-numbers 1 2 3 4 10 11 27 31 33 34 35 51 --output .tmp/campus-final/faiss-answers.jsonl
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/candidates.json --output .tmp/campus-final/agent-candidates.jsonl
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/recovery_examples.json --output .tmp/campus-final/recovery-example-runs.jsonl
python scripts/check_api.py --output .tmp/campus-final/api-dialogues.jsonl
```

浏览器验收使用 Chromium。运行 `python -m pip install playwright httpx`，再将环境变量 `CAMPUS_BROWSER_EXECUTABLE` 指向本机 Chrome 或 Edge，并运行 `python -m pytest -q tests/test_demo_browser.py`。

批量入口保留原 CSV 格式，同时写出逐题 JSONL 和带依赖版本、配置及资源 SHA-256 的 manifest。执行摘要保留节点耗时、检索记录、路由、模型调用、工具步骤、修复次数和失败节点。需要核对原始计划时显式传 `--audit-output`。

## 上一轮实测

本次使用 Python 3.11.17、RTX 4050 Laptop GPU 6 GB、Torch 2.14.1+cu126、Transformers 5.20.2、Sentence Transformers 5.7.0 和 PEFT 0.21.2。知识库为 518 篇文档、13,968 个分块。问答、检索和性能实验均调用本地真实模型。

全套 430 项测试通过，包括真实 FAISS 后端、FastAPI 并发约束、MCP 快照单测及 Chromium 渲染。

### 默认问答与检索

54 道原有回归题在改造前后逐题 CSV 一致，包含七道拒答，单题最多两次模型调用。运行中四道题进入一次修复路径。历史人工核对成绩沿用其原口径。该集合已经用于开发回归。

同时开启 FAISS 和规则补检又执行了 54 道回归题。业务状态、引用、计算数值和单位逐题一致。首次组合运行的差异仅为第 11、46 题的拒答文案。统一拒答文案后，两题用真实模型资源重新运行，CSV 分别与默认入口一致。组合运行最多两次 Qwen 调用，进程完成全部题目，无 OOM。逐题输出位于 `.tmp/campus-final/combined-answers.runs.jsonl` 和 `.tmp/campus-final/combined-refusal-check.csv`。

41 道原有检索题使用相同数据库、索引和 `40/40/25` 候选参数。评测保留前 20 个分块，按文档首次出现去重后计算文档指标。Recall 使用已标注的相关文档。该题集没有分块级标注，报告分块标注数为零。

| 模式 | 文档 Hit@5 | 文档 Recall@5 | 文档 MRR@20 |
| --- | ---: | ---: | ---: |
| BM25 | 80.49% | 79.27% | 0.7453 |
| Dense | 95.12% | 93.90% | 0.8295 |
| Hybrid + RRF | 95.12% | 93.90% | 0.8077 |
| Rerank | 92.68% | 92.68% | 0.8163 |

首次运行中各模式时间违规数为零。来源约束违规只在提供明确约束标注时统计。

### NumPy 与 FAISS

41 道题预热后交替执行两轮，共 82 对。CUDA 检索启用同步，BLAS、Torch 和 FAISS 设置为单线程。向量微基准使用预编码的 float32 查询，完整检索包含问题编码、过滤、融合和重排。

| 操作 | NumPy 中位数 / P95 | FAISS 中位数 / P95 |
| --- | ---: | ---: |
| 纯向量搜索 | 1.94 / 4.50 ms | 2.09 / 4.35 ms |
| 完整检索 | 426.53 / 556.55 ms | 432.80 / 565.00 ms |

共同记录的最大分数差是 `1.19e-7`。48 对纯向量排名因同分或 float32 近同分发生次序差异，差异位置最大分差为 `5.96e-8`。82 对中有 4 对完整检索顺序不同。12 道抽样问答逐题答案和引用一致，最高 PyTorch 分配量约 3,077 MiB。当前 FAISS 多保留约 27.3 MiB 向量载荷，完整检索没有观察到稳定提速，因此默认 NumPy。

### 冻结标准

`data/eval/incremental/candidates.json` 提供 40 道已按知识库原文标注的候选题。题目用内容键和原文定位，包含目标分组、建议划分和必要证据。运行输出逐题保存首次与补检证据，只有实测满足对应入组条件的题目才适合进入正式诊断集。字符片段与内容键命中是证据覆盖指标，答案的事实要点、数值、单位和限定条件仍需逐题核查。

| 初筛目标 | 候选 | 满足检索入组条件 | 执行补检 |
| --- | ---: | ---: | ---: |
| 同参数改写找回证据 | 10 | 0 | 0 |
| 补充其他必要来源 | 10 | 0 | 2 |
| 首轮证据充分 | 10 | 10 | 0 |
| 资料缺失后拒答 | 10 | 10 | 10 |

首轮充分组的额外模型调用为零。资料缺失 10 题均拒答。原候选中 12 次补检的第二轮检索中位数为 0.081 秒，其中 10 次的年份在语料中没有候选。由于恢复组缺少合格样本，40 题诊断集仍处于候选阶段，补检及其模型控制保持关闭。运行逐题输出位于 `.tmp/campus-final/agent-candidates.jsonl`。

随后独立运行了 10 个长格式前导压力探针和 2 个跨文档探针。6 个长格式探针以相同 `40/40/25/8` 找回全部标注证据。人工核对图书馆入馆方式、课程群设置和服兵役资助申请表三题，确认答复包含所需原文要点和正确引用。另有探针虽然恢复了证据，仍因规划或问题约束拒答，或者只返回范围原文。

两个跨文档探针分别将标注证据从 4/5 补到 5/5、从 5/6 补到 6/6。第二轮检索分别耗时 0.48 和 0.45 秒，完整答案都受上下文预算约束。以上探针用于调试和演示。逐题结果位于 `.tmp/campus-final/recovery-demos-final.jsonl`，三个可复测示例见 [恢复案例](../data/eval/incremental/recovery_examples.json)。

### API、多轮与 MCP

- 真实 HTTP 路径的第 1、31、33 道回归题与 CLI 批量入口的答案和引用一致。六组会话共 18 轮，通过 14 轮的状态、来源、历史和数值自动检查。含历史的 6 小时追问得到 144 元，引用独立发布的勤工助学管理办法。18 轮 HTTP 耗时中位数为 2.07 秒，最长 23.60 秒。
- Chromium 验证新请求和 SQLite 历史恢复中的脚本、带事件属性的图片和 SVG 都显示为文本。恶意协议未生成链接。普通 HTTP(S) 引用、换行及摘要展开通过。另验证请求取消后推理锁仍保留，忙碌的问答和删除返回 409。
- 官方 MCP Client 实际完成初始化、工具发现、两次不同检索和旧快照复用。先检索勤工助学再检索招生章程，仍能按第一份上下文计算 `24 × 12 = 288 元`，重复计算一致。外来证据、伪造 facts、非法步骤及无效 ID 被拒绝。对临时索引副本追加内容后，旧快照计算被拒绝。该次运行屏蔽外部 socket 连接，两次 CPU 检索约 5.19 和 5.09 秒，首次计算约 0.26 秒。

### BadCase

| 题目 | 分类 | 实测表现 |
| --- | --- | --- |
| REWRITE-05 | 检索失败 | 标注的原文片段首轮未覆盖，规则仍判为可继续。候选没有证明改写收益。 |
| PARTIAL-05 | 上下文不全 | 初筛时两份来源已出现，但“一个课程负责人”的计数表达触发了数值证据不足检查。后续实现允许中文数量与常见计数单位，原数字规划仍单独验证。 |
| PARTIAL-09 | 检索失败 | 题目仅显式出现 2026，转专业办法为 2025 版，全局年份约束造成另一来源未覆盖。扩展检索仍遵守该约束并拒答。 |
| M01 第 3 轮、M02 第 1–2 轮 | 规划错误 | 数值计划含非法操作、格式错误或未知字段。一次修复后拒答。 |
| M04 第 3 轮 | 执行约束 | 计划的操作数量纲不一致，执行器拒绝输出。 |
| X-02、X-04 | 上下文不全 | 补检扩展了必要来源，多文档展开后的模型输入超过预算，最终拒答。 |

以上自动检查关注指定来源、业务状态、历史归属和可核验数值。文本要点及边界条件以逐题原文核对为准。

## 前一阶段的修复与实测

Python 3.11 环境下全套 **436 项自动化测试通过**，包含 FAISS、MCP 快照、FastAPI、SQLite 会话以及 Chromium 安全渲染验证。

### 失败定位与修复

新版本 tokenizer 的默认返回值包含 `input_ids` 与 `attention_mask`。此前对整个字典取长度，长问题也会被计成 2。现在使用与生成一致的聊天模板计数，直接计算 token ID 个数。跨文档超限时，按标题保留每个指定来源，将明确条款、对象和表格片段优先纳入。其余空间同时照顾原排序靠前的整段和各来源的局部相关片段。运行日志记录压缩前后 token、段落数和来源。必需片段放不下时仍拒答。

| 原失败轮次 | 原始日志与原因 | 修复后的真实 HTTP 结果 |
| --- | --- | --- |
| M01 第 3 轮 | 历史指向 2024 年办法。正文已有两个上限，模型仍输出不支持的步骤 `in`，修复重试也是同一操作 | 周上限 8 小时、月上限 40 小时，分别核验 |
| M02 第 1 轮 | 八个首轮候选都来自收费公示的表 532。模型试图用该表生成乘法计划，两次 JSON 均无法解析 | 绑定 2026 年章程，基础标准 6800 元/生·年 |
| M02 第 2 轮 | 已正确替换为 2025 年并取到该年章程。首个方案未通过执行，修复方案含未知字段 | 绑定 2025 年章程，基础标准 6800 元/生·年 |
| M04 第 3 轮 | 问题有明确奖学金来源，历史未参与。旧模型把人数和每人费率相减。原总额识别正则也会跨越标题中的「共」 | 从正文查到本科生标准 8000 元/人·学年 |

用补强后的评测器复核旧日志，仍是上述四轮失败。旧脚本没有检查部分文本要点及多值计算输出，这次加入了精确原文片段、全部指定来源、结构化金额和周期上限检查。唯一且范围明确的已公布标准与分周期上限交由原执行器核验，条件不明时走原规划路径。四个修复轮次的 Qwen 调用为零。

原六组 18 轮全部通过，HTTP 中位数 0.961 秒。新增开发回归 5 轮全部通过，验证 2025 → 2024 → 2026 连续年份切换，以及同一文件中研究生与本科生的标准切换。两次试验分别写入 `.tmp/campus-acceptance/dialogues.jsonl` 和 `.tmp/campus-acceptance/dialogues-extra.jsonl`。

### 跨文档与兼容回归

RTX 4050 Laptop GPU 6 GB 上的真实模型配对复测。原兼容分支在以下两题仍按预算拒答，增强分支在同一输入上覆盖全部标注原文和来源。

| 案例 | 压缩前 / 实际输入 token | 实际引用锚点 | 增强耗时 | Qwen 调用 |
| --- | ---: | ---: | ---: | ---: |
| X-02 | 15,406 / 7,167 | 5/5 | 19.07 秒 | 1 |
| X-04 | 18,307 / 7,168 | 6/6 | 14.02 秒 | 1 |

输入预算为 7,168 token。两道长题的 PyTorch 峰值分配约 3,288 MiB。答复仍分别包含 7,665 和 9,142 个字符，适合展开核查原文，摘要精简仍是已知限制。输出见 `.tmp/campus-acceptance/recovery-v2.jsonl`。

兼容模式 54 道题的 CSV 与上一轮逐题一致。增强模式的 CSV、数值、单位、引用和回答状态也与兼容模式逐题一致。两种模式均为 7 道拒答，单题最多 2 次 Qwen 调用。增强模式只在第 11、46 题补检，两题均维持拒答。真实 HTTP 路径验证原多轮回归。官方 MCP Client 在屏蔽外部 socket 连接时再次完成快照计算、重复计算和资源变动拒绝，计算结果为 288 元。此次两份 54 题批次分开运行，GPU 频率有变化，耗时仅作运行记录。

### 数据隔离

- 现有 54 题与两份多轮文件用于开发回归。
- 原 40 候选和 `recovery_examples.json` 已用于分析、调试和演示，归入开发材料。
- [冻结诊断题](../data/eval/incremental/frozen_diagnostics.json) 在首次模型运行前固定题目和标注。它预设四组各 2 题，逐题保留预期行为未发生的样本。与已标注的原 40 候选、恢复示例和 41 道检索题核对，正例来源内容键无重叠。其 SHA-256 写入对比实验的 manifest。

| 冻结集预设分组 | 实测 | 满足分组条件 | 最终核验通过（兼容 → 增强） |
| --- | ---: | ---: | ---: |
| 同参数改写找回证据 | 2 | 0 | 2 → 2 |
| 跨文档补证 | 2 | 0 | 0 → 2 |
| 首轮充分且无需补检 | 2 | 2 | 2 → 2 |
| 指定资料缺失时正确拒答 | 2 | 2 | 0 → 2 |

最终核验使用指定来源中的标注原文锚点，缺失组核对拒答状态和引用。两道改写题首轮已经找到了全部标注证据。两道跨文档题也是首轮取证充分，但兼容模式因超限拒答，增强模式在一轮检索后完成回答，收益来自上下文构建。两道缺失题中，兼容模式返回了其他资料的摘录，增强模式在第二轮后拒答。真实的改写恢复和跨文档补证仍由开发回归示例覆盖，独立冻结集没有验证这两类提升。逐题原始结果见 `.tmp/campus-acceptance/frozen.jsonl`。

最终诊断对比复测命令如下。启动本机应用后运行多轮脚本。增强回归使用启动章节生成的配置。

```powershell
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/recovery_examples.json --output .tmp/campus-acceptance/recovery-v2.jsonl
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/frozen_diagnostics.json --output .tmp/campus-acceptance/frozen.jsonl
python scripts/batch_answer.py --config .tmp/settings.demo.json --input data/eval/campus_public/questions.csv --output .tmp/campus-acceptance/enhanced.csv --audit-output .tmp/campus-acceptance/enhanced-audit.json
python scripts/check_api.py --output .tmp/campus-acceptance/dialogues.jsonl
python scripts/check_api.py --cases data/eval/incremental/dialogues_extra.json --output .tmp/campus-acceptance/dialogues-extra.jsonl
```

### 历史验收判定

兼容模式通过已有回归与本机交付检查，NumPy 为默认索引。增强模式通过开发回归和现有演示，继续通过配置选择。默认启用的发布门槛仍缺独立的改写恢复与跨文档补证证据。跨文档回答偏长，兼容模式也仍可能在指定资料缺失时给出旁证摘录。维持 `agentic_retrieval=false` 和 `agent_model_control=false`。

逐题文件、实际运行配置和汇总位于 `.tmp/campus-acceptance/`。

## 演示题

1. **来源、年份与计算**。选「独立问答」，输入「根据《南京邮电大学2026年综合评价招生简章》，首选物理、再选政治和地理的考生，仅按选科条件筛选，可报专业的计划合计多少人？」展开数值计划与引用，核对 2026 年简章、选科过滤和 65 人的计算结果。
2. **遗漏来源与输入预算**。以增强演示模式启动，选「独立问答」，粘贴 `X-02` 的 `question`。执行摘要可见首轮缺少一份来源、一次补检后覆盖五份来源，输入控制在 7,168 token 以内。对照兼容模式的预算拒答，展开引用逐条核对原文。短一点的改写示例可使用同文件的 `FORMAT-04`。[恢复案例](../data/eval/incremental/recovery_examples.json)
3. **SQLite 会话与数值追问**。新建会话，依次使用 `M01` 的三道问题。首轮明确指定 2024 年办法和 12 小时，第二轮用「该办法」并改为 6 小时，第三轮追问通常的每周和每月上限。核对 288 元、144 元、8 小时/周和 40 小时/月，以及各轮引用的规则。刷新页面后可从会话列表重新读取最近三轮。[多轮原题](../data/eval/incremental/dialogues.json)

在 PowerShell 中可直接复制跨文档演示题，再粘贴到页面。

```powershell
$cases = Get-Content data/eval/incremental/recovery_examples.json -Raw -Encoding utf8 | ConvertFrom-Json
($cases.cases | Where-Object id -eq 'X-02').question | Set-Clipboard
```

## 最终交付复测

### BadCase 与修复边界

| 开发回归 | 用户指定资料 | 修复前兼容模式 | 原因 |
| --- | --- | --- | --- |
| FA01 | 2019 年图书馆 UPS 升级通知 | 引用了科研经费间接费用通知 | 日期过滤后未找到指定标题，混合检索在同年范围内回落到其他资料 |
| FA02 | 2020 年网上预约报账系统操作指南 | 引用了普通话水平测试通知 | 语料中的指南原文为 2017 版，检索回落时未能满足题目的年份与来源组合 |

原始日志显示，两题都从错误候选中选出了有效编号。编号校验只能确认片段来自候选集。原文回退会读取同一候选集，也需要来源检查。文本路由现在在拼装提示前核对明确的来源约束，检索仍可收集宽范围候选，只有匹配指定来源的原文可以进入提示或回退。缺少任一所需来源时直接拒答。作为查询对象的表单标题仍按题意参与检索。实测两题在兼容模式各检索一轮后正确拒答，增强模式各检索两轮后正确拒答，两种模式均无引用和 Qwen 调用。两题在本轮用于修复，后续计入开发回归，历史冻结文件保留原始记录。

原文摘录依赖检索和句段选择。资料标题和年份匹配只能确认范围。遇到同一份文件没有覆盖询问细节的情况，现有机制仍可能返回同主题原文。长跨文档回答复核了 X-02 的 106 个和 X-04 的 69 个所选片段，两题均未发现去除空白后的重复项或同题内整段包含项。保留完整原文和引用，既有预算优化继续只调整输入。

### 复现方法

```powershell
python scripts/screen_recovery.py --output .tmp/campus-delivery/qualification-gpu.jsonl
python scripts/batch_answer.py --input data/eval/campus_public/questions.csv --output .tmp/campus-delivery/compat.csv --audit-output .tmp/campus-delivery/compat-audit.json
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/frozen_diagnostics.json --case-numbers 7 8 --output .tmp/campus-delivery/missing-source.jsonl
python scripts/benchmark_incremental.py --backend agent --input data/eval/incremental/recovery_examples.json --output .tmp/campus-delivery/recovery.jsonl
python scripts/check_mcp.py --check-resource-change --output .tmp/campus-delivery/mcp.json
```

筛选时固定 NumPy、BM25 和 Dense 各 40 条、融合 25 条、重排 8 条。先在本地固定原问题、参考检索写法和来自指定资料的原文锚点，再运行检索。改写题要求原查询证据不全且同参数参考查询找齐。跨文档题要求原查询已经覆盖一部分证据、漏掉至少一份必需资料，聚焦遗漏来源后找齐全部锚点。已命中的具名资料可用既有原文扩展核查，避免把同文档中可直接读取的条款误计为补检。筛选阶段没有加载问答模型或运行增强策略。 [候选题与原文标注](../data/eval/incremental/delivery_candidates.json)

| 补充筛选批次 | 实测候选 | 原问题首轮已找齐 | 通过入组门槛 |
| --- | ---: | ---: | ---: |
| 查询改写恢复 | 7 | 7 | 0 |
| 跨文档补充来源 | 5 | 5 | 0 |

CPU 和 RTX 4050 两次检索的入组判定一致。12 道题均保留筛选记录。原 8 道历史诊断保持原样，其中两道缺失资料题复用为回归。独立样本仍无法估计改写恢复与跨文档补检的收益，现有恢复演示反映的是开发样本。逐题证据 ID、锚点覆盖及资源哈希见 `.tmp/campus-delivery/qualification-gpu.jsonl` 和对应的 manifest。

### 回归与资源

- 该轮自动化测试 440 项通过，包含 Chromium 安全渲染、SQLite 会话恢复与 MCP 边界测试。同源补表加入后，自动化测试为 443 项通过。奖学金差额演示在两种模式中均以一次检索、零次 Qwen 调用算得 300 元。
- RTX 4050 Laptop 6 GB 上用本地模型重跑 54 道兼容模式题。与历史基准逐题比较，答案、引用和结构化计算结果全部一致。47 道回答、7 道拒答，单题最多两次 Qwen 调用；日志记录 20 次 LoRA 规划调用和 4 次基础模型规划调用。CSV 列保持「问题、答案、参考资料」。
- 以真实模型运行兼容模式 CLI，交互输入招生计划题后返回 65 人及 2026 年简章引用，输入 `exit` 正常结束。记录见 `.tmp/campus-delivery/cli-demo.log`。
- 本地资源检查通过。数据库完整性、13,968 条索引与分块、模型和 LoRA 文件均通过检查。
- 增强模式的真实 FastAPI 回归通过原 18 轮和补充 5 轮。三个演示分别通过真实 Chromium 页面或本机 HTTP 执行。页面显示 65 人及指定简章引用，X-02 执行两轮检索并答齐五份来源，SQLite 会话给出 288 元、144 元、8 小时/周与 40 小时/月。真实结果见 `.tmp/campus-delivery/enhanced-app-demos.json`、`dialogues.jsonl` 和 `dialogues-extra.jsonl`。
- 独立 MCP Client 屏蔽外部 socket 连接，完成三项工具调用并重复验证 288 元结果。无效快照、越界证据、非法计划与资源副本变动均被拒绝。真实日志见 `.tmp/campus-delivery/mcp.json`。
- 代码检查覆盖交付源码、配置和标注中的常见凭据格式。验收脚本的生成输出位于已忽略的 `.tmp/`。本地实验目录 `outputs/` 和 `tmp/` 同样由 Git 忽略。

### 真实诊断对比

两种模式复测了历史诊断 8 道和开发恢复 3 道。按来源锚点或正确拒答判定，历史 8 道由兼容模式通过 6 道、增强模式通过 8 道。仍有两道首轮资料充分的长题，兼容模式受输入预算限制。开发样本 FORMAT-04 用相同检索参数改写后引到了所需入馆原文，模型调用仍为一次。

| 开发案例 | 补检前后证据锚点 | 装入前后输入 token | Qwen 调用 | 答复字符数 |
| --- | ---: | ---: | ---: | ---: |
| X-02 | 4/5 → 5/5 | 15,406 → 7,167 | 1 | 7,665 |
| X-04 | 5/6 → 6/6 | 18,307 → 7,168 | 1 | 9,142 |

两题引用覆盖全部标注锚点，PyTorch 峰值分配均约 3,288 MiB。本轮耗时分别为 102.03 和 70.18 秒，GPU 运行频率有波动，延迟以演示现场为准。逐题配对记录见 `.tmp/campus-delivery/diagnostics.jsonl`。

本轮沿用上次的 FAISS 实测。按同一 41 道题做两遍完整检索，NumPy 的中位数和 P95 分别是 426.53 ms 和 556.55 ms，FAISS 是 432.80 ms 和 565.00 ms。FAISS 快照另占约 27.3 MiB，12 道抽样问答的答案和引用逐题相同。交付继续默认 NumPy，规则补检和模型控制通过配置选择。

### 交付结论

兼容模式通过离线本机交付验收。增强模式通过现有开发回归和面试演示，保持可选。独立恢复样本不足，目前无法估计默认开启补检的普遍收益。FAISS 在本数据规模未观察到稳定提速，默认采用 NumPy。跨文档回答会因保留条款而偏长。资料匹配只确认来源范围，原文回退仍可能返回同一文件里的相关原文，而该原文未必覆盖问题细节。真实模型结果和运行摘要集中在 `.tmp/campus-delivery/`。
