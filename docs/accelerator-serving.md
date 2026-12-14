# Qwen3-VL 在昇腾和 NVIDIA 上部署

For DeepSeek V4.1 Flash, use the [separate 1214 service and offline checks](DEEPSEEK_1214.md). The Qwen3-VL runtime below requires its own model family.

PG 维护本项目的 vLLM 推理入口。主要部署路径使用华为昇腾与 CANN，并加载 Qwen 官方 Qwen3-VL-Instruct 权重。旧版 Qwen-VL 的依赖、Web Demo、训练脚本与历史评测仍保留，可按原文档独立运行。现代推理和旧版脚本应使用不同环境。

| 配置 | 硬件目标 | 容器镜像 | 推理精度 |
| --- | --- | --- | --- |
| `ascend-a2` | 华为 Atlas A2，含 Atlas 800I A2 | `quay.io/ascend/vllm-ascend:v0.30.0.post2` | BF16 |
| `ascend-a3` | 华为 Atlas A3，含 Atlas 800I A3 | `quay.io/ascend/vllm-ascend:v0.30.0.post2-a3` | BF16 |
| `cuda` | 支持 BF16 和镜像 CUDA 版本的 NVIDIA GPU | `vllm/vllm-openai:v0.30.0` | BF16 |

昇腾容器使用官方 CANN 运行环境，宿主机驱动及固件须按设备型号与官方版本表安装。CUDA 镜像默认使用 CUDA 13.0。驱动仅兼容 CUDA 12.9 时，可使用同版本官方 `vllm/vllm-openai:v0.30.0-cu129` 镜像，并运行后文的硬件预检。两条路径分别校验引擎选中的设备类型。项目当前没有 Atlas 300I、Ascend 950、NVIDIA 旧卡或多机运行配置。

## 启动服务

在仓库根目录操作。本工具使用 Python 3.10+ 标准库。服务宿主机需要 Linux、Docker、加速卡及相应运行环境。CUDA 还需要 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)。

```bash
# 只打印命令。可在普通开发机检查挂载、模型和设备选择。
python3 -m pg_qwenvl serve --backend ascend-a2 --devices 0 --dry-run

# 在昇腾主机上检查驱动及容器内的 BF16 矩阵乘法。
npu-smi info
python3 -m pg_qwenvl serve --backend ascend-a2 --devices 0 --preflight-only

# 启动单卡服务。Atlas A3 主机换为 --backend ascend-a3。
python3 -m pg_qwenvl serve --backend ascend-a2 --devices 0
```

```bash
# 以下两条在 NVIDIA 主机执行。
nvidia-smi
python3 -m pg_qwenvl serve --backend cuda --devices 0 --preflight-only
python3 -m pg_qwenvl serve --backend cuda --devices 0
```

预检导入匹配版本的 vLLM，检查 vLLM 平台和可见设备数量，并在每张选中卡上执行 BF16 矩阵乘法。任何失败都会终止服务启动。单机支持指定 1、2 或 4 张设备，卡数与张量并行大小一致。A3 双 DIE 容器默认挂载 `/dev/davinci0` 和 `/dev/davinci1`，同时可只选择一个节点作为推理 worker。使用其他节点时通过 `--a3-device-nodes 4,5 --devices 4` 指定与宿主机拓扑匹配的双节点和实际计算节点。先跑单卡，再用多卡对照输出和测量吞吐。

默认模型为 [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。可传 `--model Qwen/Qwen3-VL-8B-Instruct` 使用 [8B 官方权重](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。[vLLM Ascend 教程](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/Qwen-VL-Dense.html) 提供 8B 的 A2/A3 示例。本仓库将 4B 设为低资源起始配置，需在目标卡上实测。首次启动会下载权重。正式验收请用 `--revision` 固定官方权重仓库的 40 字符提交号，核对容器镜像摘要，并保存整套硬件和软件版本。

```bash
# 合并后的本地 4B 检查点。权重、配置、分词器和处理器文件都应在同一可独立挂载的目录内。
python3 -m pg_qwenvl serve --backend ascend-a2 --devices 0 \
  --checkpoint-dir /srv/models/qwen3-vl-4b-merged --offline
```

启动器使用 safetensors。密钥和本地权重路径无需写入仓库。它不会启用 `--trust-remote-code`。本地检查点需要可读的 `config.json`、匹配所选档位的模型类型与隐层维度，处理器和分词文件，以及完整的 safetensors 权重。单独的 LoRA adapter 需要先合并，Hugging Face 缓存中的相对符号链接需先物化到独立目录。

`--quantization ascend` 可用于本地 4B W8A8 候选权重。该开关需与量化产物和受支持硬件配套。用相同数据、模型谱系、处理器配置和上下文长度与 BF16 基线对照。通过硬件冒烟测试与精度门槛后再应用于实际流量。本项目未记录该组合的实机结果。

## 本地请求和实机验收

启动器默认将服务发布在宿主机 `127.0.0.1:8000`。客户端将可信本地文件转成内联数据，源文件留在客户端机器。可以给部署环境提供独立的 `VLLM_API_KEY`，客户端从 `OPENAI_API_KEY` 读取与之匹配的专用凭据。不要复用其他服务的密钥。

```bash
# 票据或文档 OCR。对精细小字请优先裁剪区域，避免整页缩放后丢字。
python3 -m pg_qwenvl infer --image ./assets/mm_tutorial/Menu.jpeg \
  --prompt '逐行输出能辨认的菜名和价格，保持原文。看不清的字段用 null。'

# 表格转结构化 JSON。下游应校验 schema、列对齐、缺失值和单位。
python3 -m pg_qwenvl infer --image ./table.png \
  --prompt '按视觉顺序提取表头和表格行，输出 {"headers":[],"rows":[]}。无法确定的单元格使用 null。'

# 图片将按命令行顺序发给模型。
python3 -m pg_qwenvl infer --image ./before.png --image ./after.png \
  --prompt '描述前后两张图中可以明确看到的差异。'

# 短视频。建议先裁剪到目标片段，避免按固定帧数采样时遗漏短暂事件。
python3 -m pg_qwenvl infer --video ./clip.mp4 \
  --prompt '按时间顺序描述可见事件，说明哪些细节无法从画面确认。'
```

成功输出一条 JSON，包含 `text`、`model`、`latency_ms`、`usage` 和 `finish_reason`。计时包括 HTTP、服务排队、推理与响应读取，排除本地文件预读及编码。它不包含流式首字延迟。应用应检查 `finish_reason` 和结构化输出，避免把截断结果当成最终业务记录。

```bash
python3 -m pg_qwenvl smoke > smoke.json

# 用自建的有标签样本验证视频路径。
ffmpeg -f lavfi -i color=c=blue:s=160x160:r=12:d=2 \
  -f lavfi -i color=c=red:s=160x160:r=12:d=2 \
  -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0' \
  -c:v libx264 -pix_fmt yuv420p ./color-transition.mp4

python3 -m pg_qwenvl smoke --video ./color-transition.mp4 \
  --video-prompt 'List colors shown, in time order. Reply with two English color words.' \
  --video-expected 'blue red' > smoke-video.json
```

冒烟检查包含文字、两张反色单图和双图顺序，选传视频标签时增加时间顺序检查。检查失败时返回非零。冒烟分数只说明接入是否通过这些小样本，不应作为业务精度。在目标卡上保存容器摘要、驱动固件版本、权重修订、设备预检 JSON、冒烟输出以及业务评测，无卡 CI 的单元测试不能替代实机记录。

## 生成实机验收证据

`qualify` 从当前 Git 提交复制推理代码，用 Docker 创建独立容器并分配随机回环端口。它确认模型列表仅包含所选模型，确认未认证请求被拒绝，并在每次推理后核对响应的模型 ID。设备预检来自同一容器。工具只停止和删除本次创建、标签匹配的容器。

准备使用权利清晰的本地图片和 MP4。验收文件至少各包含一个纯文本、单独图片和单独视频任务，每类使用不同的提示词。文件路径相对于清单目录。用简短、确定可核验的答案，并提交至少一组改变画面仍使用相同提示词的对照样本来检验模型是否依赖媒体输入。示例中的标签应替换成实际画面的人工标注。

```json
{
  "version": 1,
  "cases": [
    {"id":"text-add","prompt":"Return only the sum of 24 and 18.","expected":"42","media":[]},
    {"id":"receipt-total","prompt":"Enter only the receipt total, without a currency symbol.","expected":"367.50","media":[{"kind":"image","path":"receipt.png"}]},
    {"id":"clip-event-order","prompt":"Name the two actions shown in chronological order.","expected":"door opens then light turns on","media":[{"kind":"video","path":"event-order.mp4"}]}
  ]
}
```

```bash
# 将 MODEL_REVISION 设置为官方权重仓的完整提交号。
python3 -m pg_qwenvl qualify --backend ascend-a2 --devices 0 \
  --revision "$MODEL_REVISION" --fixtures /srv/pg-vl/qualification/cases.json \
  --evidence-dir /var/tmp/pg-qwenvl-ascend-evidence

python3 -m pg_qwenvl qualify --backend cuda --devices 0 \
  --revision "$MODEL_REVISION" --fixtures /srv/pg-vl/qualification/cases.json \
  --evidence-dir /var/tmp/pg-qwenvl-cuda-evidence
```

可以用 `--checkpoint-dir` 替代远程修订号。工具会在运行前后对检查点做流式文件哈希，大权重需要预留额外的磁盘读取时间。建议使用已预拉取的官方镜像摘要，并通过 `--container-image` 指定。镜像缓存未命中时，下载时间计入 `--startup-timeout`，默认 900 秒。每条推理请求默认超时 120 秒。验收目录必须为新目录，报告会写入 `evidence.json`。遇到宿主机或后端错误时报告保存失败阶段。清理失败会让验收失败，并给出可核对的容器标识。

默认报告保存 Git 提交、模型修订或权重清单哈希、容器镜像 ID 和可见分发摘要、设备预检、运行配置、用例及媒体哈希、逐条核验结果和延迟。客户端发送的是按哈希记录的临时媒体副本。报告默认省略输入提示词、源文件路径、答案和密钥。只有在受控目录下需排查具体回答时才加 `--retain-text`。此文件是受信操作环境产生的验收记录，仍需独立复核，无法替代硬件远程证明或业务评测。

单卡冒烟成功后，再使用 [项目评测工具](../pg_eval/README.md) 产出 OCR、表格、视觉与时间顺序的独立结果。在两套硬件分别验收时，应使用完全相同的权重修订和媒体清单。请将实机验收和留出集结果分开保存。

## 资源设置与上线边界

- 默认 8192 上下文、4 并发序列、4 张图、1 个视频，视频默认以 12 帧为采样目标。启动器支持降低图片数量、视频数量、上下文和并发。用 4B 单卡基线先跑文档与视频，再根据上下文和显存调整。
- `--limit-mm-per-prompt` 中的图像和视频宽高是 vLLM 启动性能剖析的合成尺寸，不能限制真实输入分辨率。视频采样目标也不能替代解码像素和时长限制。该客户端为单个 PNG、JPEG 或 WebP 限定 8 MiB，为单个 MP4 限定 20 MiB，整条请求的源媒体累计 24 MiB。文件头检查只确认基本格式。
- 支持受控客户端访问的内网样机。默认仅发布回环端口，vLLM 禁止请求方使用本地文件路径，并使用保留域名和禁止重定向来约束远程媒体 URL。生产入口需要在网关统一做访问控制、限速、请求体上限、可信媒体校验和视频解码预算，并禁止工作负载出网。直接开放 vLLM API 会绕过本客户端的控制。
- `--offline` 限制 Hugging Face Hub 下载。隔离环境还需自行配置出站策略和预置镜像，保障文档、视频及日志不离开指定网络。
- 默认以 eager 模式建立参考基线。在目标机器完成正确性验证后，用 `--graphs` 测量设备图执行带来的变化。对照日志保留 P50 和 P95 延迟、吞吐、OOM 比例、设备利用率与逐任务业务指标。
- 若启动时出现 `libatb.so` 或设备不存在，先在宿主机运行 `npu-smi info`，再检查 CANN、NNAL、Atlas 系列及设备映射。CUDA 预检提示 CUDA driver 不兼容时，核对容器镜像与宿主驱动。
- 若启动或推理时显存不足，优先把 `--max-seqs` 降为 1，适度降低上下文和媒体数量，再评估更大显存或多卡。OCR 结果不稳时，先保留原始截图与人工标注，针对小字号、表格跨行和文档模板分别评测。

## 无卡开发验证

```bash
python3 -m unittest discover -s tests -p 'test_qwenvl*.py' -v
```

该测试覆盖三条容器规划、设备预检分支、本地检查点校验、媒体编码与顺序、请求上限、OpenAI 接口契约以及冒烟失败条件。HTTP 测试使用回环模拟端点，未加载权重或执行推理设备内核。

## 官方参考资料

- [vLLM Ascend v0.30.0.post2 安装与 Atlas A2/A3 镜像](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)
- [vLLM Ascend 模型支持矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_models.html)
- [vLLM v0.30.0 NVIDIA 镜像与构建产物](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- [vLLM v0.30.0 引擎参数](https://docs.vllm.ai/en/v0.30.0/configuration/engine_args/)
- [vLLM 权限边界和生产安全设置](https://docs.vllm.ai/en/v0.30.0/usage/security/)

如需让设备预检、精度回归和延迟来源都关联到同一个容器，使用 `--eval-data` 传入只含任务与媒体的目录。冒烟通过后，工具在清理容器前执行 `--eval-split dev|test` 中的全部任务，将原始回答与逐条延迟保存在新建的私有验收目录内。它按媒体哈希生成临时副本，最多支持 1000 条任务和 2 GiB 媒体。冒烟和留出集不得共用相同的媒体文件。参考答案不进入容器，也不会由验收进程读取。按[双平台验收流程](../pg_acceptance/README.md)核对这两份输出的哈希，再独立评分。
