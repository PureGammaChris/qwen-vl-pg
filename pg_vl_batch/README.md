# Qwen 多模态批处理

> **由 PG 维护。**

`pg_vl_batch` 把 JSONL 请求分批发送给运行中的 Qwen OpenAI 兼容服务。支持文本、单图、多图、MP4 以及图像和视频混合请求。SQLite 保存尝试次数和处理状态。进程中断后可以使用同一份清单继续，导出始终按清单原始顺序排列。

批处理在 Python 3.10+ 的 Linux 或 macOS 上运行，仅使用标准库和仓库已有的 Qwen 客户端。模型服务独立启动。命令不会下载权重或修改部署。默认只访问回环地址。本项目的 [部署说明](../docs/accelerator-serving.md) 提供 vLLM 示例。

## 1. 准备请求清单

每行是一个 JSON 对象，必须包含 `version`、`id`、`prompt`、`max_tokens` 和 `media`。请求 ID 在清单内唯一，`version` 固定为 1。空的 `media` 表示文本请求。图片支持 PNG、JPEG、WebP，视频支持 MP4。媒体数组中的位置就是发送给模型的顺序。每条最多 4 张图片和 1 段视频，图片最高 8 MiB、视频最高 20 MiB，合计最高 24 MiB。

在素材目录中可以用以下示例创建清单。先准备 `receipt.png` 和 `clip.mp4`。不需要视频的请求可以删除视频项。

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

def asset(kind, filename):
    data = Path(filename).read_bytes()
    return {"kind": kind, "path": filename, "sha256": hashlib.sha256(data).hexdigest()}

def request(ident, prompt, sources, max_tokens=128):
    return {"version": 1, "id": ident, "prompt": prompt, "max_tokens": max_tokens, "media": sources}

rows = [
    request("help-01", "用一句话解释发票号与订单号的区别。", []),
    request("invoice-01", "输出票据总额。看不清时输出 null。", [asset("image", "receipt.png")]),
    request("clip-01", "描述视频中出现的两个动作，并保持时间顺序。", [asset("video", "clip.mp4")]),
    request("pair-01", "比对首图与视频后半段能够看到的变化。", [
        asset("image", "receipt.png"), asset("video", "clip.mp4")
    ]),
]
with open("requests.jsonl", "x", encoding="utf-8") as output:
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), file=output)
PY
```

媒体路径相对于清单目录，可用 `--media-root` 指定独立素材根目录。绝对路径、远程媒体 URL、路径穿越、媒体符号链接和非普通文件会被拒绝。每次发送前，工具会读取、核对源字节的 SHA-256，再把通过校验的临时副本交给模型客户端。清单允许空格和不同 JSON 键顺序，内容及请求顺序决定任务指纹。单批最多 10,000 条，清单最多 32 MiB。

## 2. 运行、恢复和导出

在仓库根目录执行命令。目标服务必须在 `/v1/models` 中列出所选模型，通常是 `Qwen/Qwen3-VL-4B-Instruct`。每条响应需返回相同的模型 ID。

```bash
mkdir -p "$HOME/.local/state/pg-vl"
python3 -m pg_vl_batch run \
  --manifest /path/to/requests.jsonl \
  --workdir "$HOME/.local/state/pg-vl/sample" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-4B-Instruct \
  --parallel 2 --max-attempts 3

python3 -m pg_vl_batch status --workdir "$HOME/.local/state/pg-vl/sample"
python3 -m pg_vl_batch export --workdir "$HOME/.local/state/pg-vl/sample" --output ./results.jsonl
```

带身份验证的服务从环境变量 `PG_VL_BATCH_API_KEY` 读取专用密钥。密钥不进入请求清单、SQLite 或导出文件。如果明确需要访问外部服务，使用受信任的 HTTPS 地址并传入 `--allow-remote`。发送前确认数据可以离开当前设备。回环请求不走代理。模型 ID 检查能发现返回模型与所选名称不符的情况，权重版本仍应由服务部署方提供。

同一个工作目录只允许一个写入进程，也能够用 `status` 查看已提交的进度。工作目录应是新的，或为当前操作者拥有且权限为 `0700` 的专用目录。保持清单、素材根目录、服务地址、模型、单次超时和尝试预算不变，重新执行原 `run` 命令即可继续。默认可调整 `--parallel`，范围 1 至 8。开启下述计时后，并发数也必须保持不变。不同服务或修改后的任务使用新的工作目录。请选择本地文件系统存放 SQLite，避免把活跃任务状态放在不保证锁和同步语义的共享盘。

### 可选的本机 Flash 1214 对照

使用 `--profile deepseek-1214` 会选择独立服务 `http://127.0.0.1:8001/v1`。可以用 `--base-url http://127.0.0.1:端口/v1` 变更端口。服务需要在模型列表和每条回复里都返回 `deepseek-ai/DeepSeek-V4.1-Flash-1214`。该配置不接受 `--allow-remote`、其他模型名或滚动别名，不转发默认批处理和云端密钥。请勿将服务暴露到公网。

每行允许文本或单张图片。只要清单中有视频或多图请求，整批会在创建工作目录和探测服务前退出。图片沿用批处理客户端的大小、类型和哈希校验。原有 Qwen 默认值和视频流程保持不变。

`run` 和 `status` 输出的 `target_hf_revision` 是预期的上游权重版本。SQLite 把该字段及配置名纳入续跑条件，版本或配置改变后必须使用新工作目录。版本 1 导出格式保持不变，请另外保留服务端实际权重、部署配置和硬件记录。参见[配对评分示例](../docs/DEEPSEEK_1214.md#同一批票据分开运行再配对评分)。

### 可选的逐条端到端计时

首次 `run` 加 `--record-timing`，续跑时保留该选项和相同的 `--parallel`。导出命令会自动选择版本 2。原有工作目录和默认运行继续使用版本 1，不能中途切换模式。比较两次运行时请在两边使用相同的并发数、请求超时和尝试预算。

版本 2 在每行增加 `timing`。其中 `started_at` 为首次预留尝试的 UTC 时间，尚未派发时为空。`interrupted` 标记是否有尝试因进程中断而无法确认结果，重试成功后仍保留。`policy` 记录 `parallel`、`request_timeout` 和 `max_attempts`。

[离线评分器](../pg_vl_batch_quality/README.md#compare-accuracy-and-end-to-end-time)用成功或失败行的 `completed_at` 减去 `started_at`。这个区间包含本地媒体处理、所有尝试、退避和期间的停机时间，不含启动探测和首次派发前的排队时间。使用主机的 UTC 时钟，计时期间请避免校时跳变。并发任务有重叠，不能把逐条耗时相加当作整批耗时。

### 停机和重试行为

| 状态 | 行为 |
| --- | --- |
| `pending` | 尚未尝试，恢复时会正常发送 |
| `running` | 已预留一次尝试。当前进程仍可能在处理响应 |
| `retry` | 记录了可重试的错误，等待退避期后再次发送 |
| `succeeded` | 已持久化完整回答，恢复时跳过 |
| `failed` | 输入、协议或输出有永久错误，或者尝试预算已经用完 |
| `uncertain` | 上次进程在请求结论落盘前结束。服务端仍可能已经处理过这次请求 |

默认每条只尝试一次。使用 `--max-attempts 2` 至 `5` 才会对临时网络错误和 HTTP 408、425、429、500、502、503、504 自动重试。退避期从 1 秒开始倍增，写入任务状态。权限错误、媒体校验失败、模型 ID 不匹配以及被截断的生成均不会自动重试。单次超时默认 90 秒，可用 `--request-timeout` 设置。服务端可能已经处理超时请求，重试可能重复推理或计费。

一次 Ctrl+C 会停止新派发，并等待已派发的请求写入结果。遇到强制退出，下一次运行会把未结算尝试标记为 `uncertain`。确认接受潜在重复、且尝试预算仍有余额时，在原命令加 `--retry-uncertain`。应用需要服务端幂等或结算凭据才能确认某个请求只执行一次。当前 HTTP 接口未提供这个保证。

## 3. 导出和错误检查

导出文件使用稳定行序，独占创建，已有文件不会被覆盖。每行包含输入指纹、模型名称、尝试次数和结果。成功的 `result` 字段包含 `text`、`model`、`latency_ms`、`finish_reason` 与 `usage`。失败的 `error` 字段只包含 `code`、`http_status` 和 `retryable`，不会写入服务响应正文。正在执行的批次也可导出已提交状态，之后使用新的导出路径查看更新。

| 导出字段 | 含义 |
| --- | --- |
| `ordinal` | 请求在输入清单中的位置，从 0 开始 |
| `modalities` | `["text"]`、`["image"]`、`["video"]` 或 `["image","video"]` |
| `request_sha256`、`manifest_sha256` | 单行与有序整批的规范化输入哈希 |
| `attempts`、`completed_at` | 已预留尝试数，终态的 UTC 时间 |
| `result.latency_ms` | 单次成功请求的 HTTP 往返，含排队、生成和响应读取，排除本地媒体准备 |
| `error.retryable` | 此错误类型可考虑再次发送。实际是否重试取决于状态及尝试预算 |

常见错误码包括 `media_digest_mismatch`、`media_unavailable`、`media_invalid`、`media_too_large`、`http_error`、`transport_error`、`response_protocol_error`、`response_too_large`、`unexpected_finish_reason`、`truncated_output` 和 `request_outcome_unknown`。SQLite 中可以查询每次尝试的时间和结果类别。模型原始回答可能包含敏感数据，应以受控方式保存。判断批处理是否全部成功可使用 `run` 的退出码。0 表示全部完成，1 表示仍有未成功行，2 表示配置、服务探测或本地状态错误，130 表示操作员中断。

```bash
python3 -m unittest discover -s pg_vl_batch/tests -v
```

本地测试覆盖实际回环 HTTP、并发上限、混合素材顺序、媒体完整性、权限、请求指纹、退避、突然终止后恢复以及导出的稳定顺序。传输测试的 HTTP 服务是替身。
