# 南京邮电大学离线校园问答系统

这是一个可以在本地离线运行的南邮校园问答项目，回答依据是学校公开发布的资料。你可以在终端里直接提问，也可以批量导入问题，把答案和参考资料导出为 CSV。

项目用 LangGraph 组织问答流程。遇到学费、人数等需要计算的问题，模型先列出计算步骤，再由程序核对资料并完成计算。如果依据不足，或计算步骤有问题，系统会说明无法确认。

## 1. 解压代码和资源

准备两个文件：

- 代码包：从 GitHub 下载的源码 ZIP。
- 资源包：从 [Hugging Face 资源仓库](https://huggingface.co/datasets/Lumos000/campus-rag) 下载 `campus-rag-resources.zip`，包含模型、LoRA 权重、数据库和索引。

将代码包解压后，在包含 `app.py` 和 `pyproject.toml` 的目录打开 PowerShell。后续命令均从这个项目根目录运行。

把资源包放入刚解压的项目根目录，在 PowerShell 执行以下命令。源码和资源包都带有相同的 `config/resources.json`，所以首次合并解压需要 `-Force`。

```powershell
Expand-Archive -LiteralPath .\campus-rag-resources.zip -DestinationPath . -Force
```

也可以使用解压软件。解压后应有以下目录结构：

```text
CampusRAG/
├── app.py
├── pyproject.toml
├── config/
├── scripts/
├── src/
├── models/
│   ├── Qwen3-0.6B/
│   ├── bge-small-zh-v1.5/
│   ├── bge-reranker-base/
│   └── adapters/planner_lora/step_300/
└── data/processed/campus_public/
    ├── campus_public.db
    └── index/
```

资源解压完成后，直接进行下面的安装和运行步骤。

## 2. 安装运行环境

在项目根目录的 Conda PowerShell 中执行：

```powershell
conda create -n campusrag python=3.11
conda activate campusrag
python -m pip install -e ".[lora]"
```

已有 Python 3.11 的 Conda 环境时，激活该环境并执行最后一条安装命令即可。依赖安装需要联网，安装完成后的问答可以断网运行。

程序会自动使用可用的 CUDA 显卡，没有可用显卡时使用 CPU。若需要使用 NVIDIA 显卡，请安装与本机驱动匹配的 CUDA 版 PyTorch。已验证的设备为 RTX 4050 Laptop 6GB；CPU 推理速度和内存占用需按实际设备确认。

## 3. 检查资源

保持 Conda 环境已激活，在项目根目录执行：

```powershell
python scripts/check_database.py
python scripts/check_offline.py
```

检查结果中的 `checks` 和 `ok` 项应为 `true`。如果提示文件缺失，检查资源包是否完整解压到了 `app.py` 所在目录。

## 4. 在终端输入问题

执行：

```powershell
python app.py
```

首次加载模型需要等待一段时间。出现 `问题>` 提示后，输入问题并按回车，例如：

```text
南邮离线校园问答。输入 exit 退出。

问题> 根据2026年本科招生章程，工科类优势学科专业的学费和住宿费预收标准分别是多少？
```

程序会输出答案和可用的参考资料。可继续提问，或在 `问题>` 提示处输入 `exit` 并按回车，返回 PowerShell。下面的 Web 和 MCP 启动命令分别对应独立入口，请按需选用。

以后从项目根目录打开终端时，激活同一个环境再启动：

```powershell
conda activate campusrag
python app.py
```

## 5. 批量测试并导出结果

将测试题保存为 `questions.csv`，放在项目根目录。文件采用 UTF-8 编码，第一行为列名 `问题`，之后每行一道题：

```csv
问题
图书馆如何办理续借？
2026年本科生住宿费标准是多少？
```

可使用 Excel 编辑一列题目，第一格填写“问题”，再另存为“CSV UTF-8（逗号分隔）”。如果收到的是 XLSX 或 Word 文件，先整理为上述 CSV 格式。

运行：

```powershell
python scripts/batch_answer.py --input questions.csv --output results.csv
```

等待全部题目处理完成后，项目根目录会生成 `results.csv`。输出采用 UTF-8 with BOM 编码，固定包含三列：

```csv
问题,答案,参考资料
```

生成的 `results.csv` 可单独交给评测方。默认使用配套的校园数据库和数值规划 LoRA。

文件也可以放在其他位置，命令中填写完整路径，含空格的路径用双引号包住：

```powershell
python scripts/batch_answer.py --input ".\测试题 示例\questions.csv" --output ".\测试结果 示例\results.csv"
```

如需先使用项目附带的 54 道问题试运行，执行：

```powershell
python scripts/batch_answer.py --input data/eval/campus_public/questions.csv --output .tmp/sample_results.csv
```

附带的参考输出位于 `data/eval/campus_public/answers.csv`。

## 6. 本机演示与评测

原始兼容模式可直接运行 `python app.py`，也可安装 Web 扩展后启动本机界面。两种入口默认使用 NumPy，并加载随资源包提供的数值规划 LoRA。

### Web 兼容模式

在项目根目录激活前面安装项目时使用的 Conda 环境，先安装 Web 扩展。

```powershell
python -m pip install -e ".[lora,api]"
```

在同一个终端运行 `python -m pip show fastapi uvicorn` 确认两个包都显示版本，再启动服务。等待终端显示 `Application startup complete`。

```powershell
python -m campus_rag.api
```

退出时，在服务终端按一次 Ctrl+C，等待退出日志和 PowerShell 提示符。新建会话后，最近三轮保存在本地 `.tmp/campus-rag-runtime.db`，服务重启后可继续读取。[本地问答页](http://127.0.0.1:8000/)

### Web 增强演示模式

沿用已安装的 Web 扩展。如有兼容模式的 Web 服务正在运行，先在它的终端按 Ctrl+C，再生成配置副本并启动增强模式。

```powershell
python -c "import json; from pathlib import Path; p=Path('.tmp'); p.mkdir(exist_ok=True); c=json.loads(Path('config/settings.json').read_text(encoding='utf-8')); c['agentic_retrieval']=True; (p/'settings.demo.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf-8')"
python -m campus_rag.api --config .tmp/settings.demo.json
```

### 独立 MCP

先在使用 MCP 的 Python 环境中安装扩展。

```powershell
python -m pip install -e ".[mcp]"
```

MCP 宿主可通过 stdio 启动 `python -m campus_rag.mcp_server`。如需验证工具及快照失效，直接运行下面的 SDK Client，它会启动自己的 Server。

```powershell
python scripts/check_mcp.py --check-resource-change --output .tmp/mcp-check.json
```

问答摘要保存在 `.tmp/cli-runs.jsonl` 或 CSV 同目录的 `.runs.jsonl`，页面可在回答下展开同类执行摘要。架构、API、可复现面试演示、真实实验和已知限制见 [增量实现与交付验收](docs/incremental.md)。

默认配置使用 NumPy。FAISS 需单独安装 `.[faiss]` 并从资源包里的向量生成派生索引。当前数据规模的完整检索实测未观察到明显提速。随附 54 题用于开发回归，Agentic RAG 的独立恢复样本仍不足，跨文档回答可能较长。原文回退受已检索证据的覆盖范围限制。[实验口径与限制](docs/incremental.md#交付结论)
