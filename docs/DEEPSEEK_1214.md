# DeepSeek V4.1 Flash 1214 与华为昇腾

由 PG 维护。此页适用于当前源码，使用 Python 3.10 或更高版本。独立的对照工具保留原有 Qwen3-VL 流程。请先在仓库根目录执行下列命令。

## 选择运行方式

| 用途 | 模型与运行环境 |
| --- | --- |
| 原生推理 | [按原指南启动 Qwen 服务](accelerator-serving.md)，使用 vLLM Ascend 的独立端口 |
| 本地对照 | 单独部署支持 `deepseek_v41` 和图文输入的推理服务。默认只请求 `127.0.0.1:8001`，不会自动切换云端 |
| 官方 API | 显式使用 `--hosted`。官方 `deepseek-flash` 随服务更新，2026-12-14 对应 1214，不能用它锁定历史版本 |

DeepSeek [更新日志](https://api-docs.deepseek.com/zh-cn/updates/)说明本次训练使用英伟达 GPU 与昇腾 950DT。PG 尚未在昇腾实卡上验证 1214 的算子、精度、显存占用或吞吐量。不要将此权重交给原生 Qwen3-VL 加载器。部署时应确认推理引擎支持该架构、FP8 权重、视觉编码器和实际设备的并行方案。

## 获取权重并离线检查

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [官方推理参考](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference)

下载完整权重需要数百 GB 空间。只有自托管才需要下载。安装 Hugging Face CLI 后，可按下面的发布提交下载。使用 ModelScope 时，请在该平台独立记录版本，并将本地目录传给同一个检查命令。

```bash
python -m pip install -e .
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir ./models/flash-1214
python -m pg_qwenvl.deepseek check ./models/flash-1214
```

`check` 读取配置、对话模板、可选索引和 48 个原始分片的文件头，核对张量偏移和文件长度。它不执行模型代码，也不读取全部权重。相同布局的旧版本或等长数据损坏可能通过检查。请保留下载版本和发布方文件摘要，另行比对。转换过的权重需要用对应引擎检查。

## 用同一张图做对照

```bash
python -m pg_qwenvl infer --image page.png --prompt '只返回发票总额'
python -m pg_qwenvl.deepseek infer --port 8001 --image page.png --prompt '只返回发票总额'
```

服务必须支持 `/v1/chat/completions` 并返回请求的模型名。服务使用自定义别名时加 `--served-model`。名称匹配只检查路由，权重版本需在服务端确认。单次请求接受一张不超过 8 MiB 的 PNG 或 JPEG。输出含模型名、单次请求耗时和回答。未正常结束的回答会报错。

仅在允许外发且已设置 `DEEPSEEK_API_KEY` 时使用下面的命令。它将提示词和选定的图片发送至官方付费服务。请使用脱敏样本。

```bash
python -m pg_qwenvl.deepseek infer --hosted --image sample.png --prompt '只返回发票总额'
```

## 同一批票据分开运行再配对评分

假设已按[批处理评测说明](../pg_vl_batch_quality/README.md)准备好两个目录。设置 `DATA_MODEL_VIEW` 指向任务和媒体目录，设置 `DATA_WITH_GOLD` 指向离线评分用的同一批任务、媒体和参考答案。以下示例使用开发集 OCR，两个本机服务分别监听 8000 和 8001 端口。

```bash
mkdir -m 700 paired-ocr
python -m pg_vl_batch_quality prepare --data "$DATA_MODEL_VIEW" --split dev --family ocr \
  --output paired-ocr/requests.jsonl
python -m pg_vl_batch run --manifest paired-ocr/requests.jsonl --media-root "$DATA_MODEL_VIEW" \
  --workdir paired-ocr/qwen --parallel 2 --record-timing
python -m pg_vl_batch run --manifest paired-ocr/requests.jsonl --media-root "$DATA_MODEL_VIEW" \
  --workdir paired-ocr/flash --parallel 2 --record-timing --profile deepseek-1214
python -m pg_vl_batch export --workdir paired-ocr/qwen --output paired-ocr/qwen.jsonl
python -m pg_vl_batch export --workdir paired-ocr/flash --output paired-ocr/flash.jsonl
python -m pg_vl_batch_quality score --data "$DATA_WITH_GOLD" --split dev --family ocr \
  --manifest paired-ocr/requests.jsonl --baseline paired-ocr/qwen.jsonl --candidate paired-ocr/flash.jsonl \
  --expect-baseline-model Qwen/Qwen3-VL-4B-Instruct \
  --expect-candidate-model deepseek-ai/DeepSeek-V4.1-Flash-1214 --output paired-ocr/score.json
```

中断后，只重跑对应的 `run` 命令即可恢复进度。更换服务或目标版本时使用新工作目录。Flash 批处理仅连接本机，使用固定模型 ID，不继承任何服务密钥，拒绝视频和多图请求。详情见[批处理约束](../pg_vl_batch/README.md#可选的本机-flash-1214-对照)。导出与报告不会覆盖同名文件。

### 解读配对报告

评分器核对模型名、输入指纹和任务清单，按任务 ID 配对。严格准确率以完整清单为分母，缺失、失败和非正常停止都算未答对。两组应保持相同的硬件条件、预热、并发、超时和尝试预算。后面三项由评分器核对，硬件和预热需自行记录。

| 报告字段 | 如何解读 |
| --- | --- |
| `paired.latency` | 仅比较两边都正常结束的最后一次 HTTP 请求。`--max-p95-ratio` 仍只约束这个指标 |
| `paired.end_to_end` | 从每条首次预留尝试到最终成功或失败，含媒体准备、重试和退避。看 `matched_terminal` 和 `matched_fraction` 确认覆盖率，未完成的行没有耗时 |
| `paired.end_to_end.paired_delta` | 先按任务计算 Flash 减 Qwen 的毫秒差，再取 p50、p95、p99。负值表示 Flash 更快 |
| `paired.end_to_end.quality_regression_ordinals` | Qwen 答对、Flash 未答对的清单序号，从 0 开始。可回到受控环境逐条复核 |

`paired.end_to_end.pareto_improvement` 为 `true` 表示这批任务上准确率不降、p50 和 p95 均不增加，且至少一项严格改善。完全持平或出现指标退化时为 `false`。计时缺失或精度不足、策略不同、出现未结算尝试、失败或非正常结束、独立任务组少于两组、双方均未答对任何任务时，结论为 `null`，原因见 `inconclusive_reasons`。该结果仅描述本次样本，不代表统计显著性或昇腾实卡性能。

## 用独立工具比较其他任务的质量和耗时

[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)给出的 Terminal-Bench 4.1 得分从 1017 的 39.2 提高到 1214 的 61.1，OSWorld V2.1 从 78.9 提高到 83.3。官方将等待时间的改善归因于并行调用工具。以上是上游评测。PG 对照时需要单独测量本地端到端时间。

固定样本、硬件、并发、预热、工具权限和评分规则。用独立评分器生成两份 JSON 数组，每项包含唯一任务编号、是否通过和端到端毫秒数。保留失败与超时，计入重试和工具等待。示例数据仅用于验证命令。

```bash
printf '%s\n' '[{"id":"page-1","passed":true,"elapsed_ms":900}]' > baseline.json
printf '%s\n' '[{"id":"page-1","passed":true,"elapsed_ms":750}]' > candidate.json
python -m pg_qwenvl.deepseek compare baseline.json candidate.json
```

任务集合必须相同。通过数不减少、耗时中位数不增加，且至少一项严格改善时，`pareto_improvement` 为真。即使总体改善，也要逐个复核 `regressed_ids`。单次示例不能用于推断硬件性能。

## 电脑操作和递归自我改进

- [Computer Use](https://api-docs.deepseek.com/guides/computer_use/) 需要有权限的客户端执行动作并返回新截图。可先比较脱敏截图中的下一步建议，再在隔离桌面中测试多步任务，记录成功率和工具等待。此命令只返回文本，不执行点击、键盘输入或系统命令。
- 官方强调了编写训练算子和设计基础设施的能力。PG 的迭代建议是从开发集失败案例提出修订，人工审阅后重跑固定评测，再用保留集验收。仅将通过审核的训练样本送入[蒸馏与量化流程](../pg_vl_optimization/README.md)，避免测试标签进入训练集。推理不会自动修改模型权重或上线新版本。
