# LLM_infer 本地工作后端

日常单用户、Turbo 和共享网关服务 `qwen3.8-27b-fp8`，总窗口为 262144 tokens。DSH 日常主路由用 8K 输出预算，
长任务可选 16K。服务器启动脚本使用现有 Conda `infer` 环境和本地 FP8 权重。
Qwen 共享网关将同一 API 的请求分给两个 vLLM 副本。DeepSeek V4.1 Flash 使用独立运行时和原生
1,048,576-token 窗口，按需使用八张卡。以下是默认 Base URL。[依赖清单](requirements.txt)

| 使用场景 | 地址 | 默认 GPU | 从哪里开始 |
| --- | --- | --- | --- |
| 在 A100 服务器上运行 DSH | `http://127.0.0.1:18038/v1` | 0、1 | [日常使用](#日常使用) |
| Qwen 多人共享 | `http://127.0.0.1:18050/v1` | 2、3 和 4、5 | [启动共享网关](#课题组共享服务) · [Windows 接入](#windows-接入) |
| Qwen 单用户百万上下文 | `http://127.0.0.1:18039/v1` | 0、1、2、3 | [百万上下文](#百万上下文) |
| DeepSeek V4.1 Flash 单用户 | `http://127.0.0.1:18042/v1` | 0–7 | [DeepSeek 启停](#deepseek-v41-flash) |
| DeepSeek V4.1 Flash 共享 | `http://127.0.0.1:18052/v1` | 0–7 | [DeepSeek 共享网关](#deepseek-共享网关) |

## 日常使用

在服务器上启动单用户服务。默认模式是 `CUDA Graph (FULL_DECODE_ONLY)`。

```bash
cd /mnt/data2/yxj/LLM_infer
./scripts/serve_qwen.sh start
./scripts/serve_qwen.sh status
```

`status` 显示「启动中」时，稍后再查。看到「就绪」和 `262144 tokens` 后，进入实际项目目录。
用 `/model` 选「Qwen 本地 256K」，状态栏应显示 `qwen3.8-27b-fp8` 和「Qwen 工作」。
需要在线 DeepSeek 时也在 `/model` 切换。首次引导可按 Esc 跳到会话。

```bash
cd /path/to/your/project
/mnt/data2/yxj/LLM_infer/scripts/dsh_qwen.sh
```

用完后在项目根目录执行 `./scripts/serve_qwen.sh stop` 释放 GPU。服务由 tmux 托管，
退出 DSH 或断开 SSH 后仍保持运行。

### 切换 CUDA Graph 和 Eager

| 操作 | 项目根目录命令 |
| --- | --- |
| 已停服，直接启动 Eager | `./scripts/serve_qwen.sh start eager` |
| 运行中切到 Eager | `./scripts/serve_qwen.sh restart eager` |
| 运行中切回 CUDA Graph | `./scripts/serve_qwen.sh restart graph` |
| 查看模型、窗口和模式 | `./scripts/serve_qwen.sh status` |
| 检查 API 是否就绪 | `./scripts/serve_qwen.sh health` |
| 查看日志或 GPU | `./scripts/serve_qwen.sh logs -f` 或 `./scripts/serve_qwen.sh gpu` |

重启前等当前生成与子任务结束，切换后检查 `status`。原会话可通过同一端口继续提问。
需要换卡时，主配置中的 `service.gpus` 张数应与 `tensor-parallel-size` 一致。
[vllm.yaml](configs/vllm.yaml) · [本地 DSH 补丁](configs/dsh-qwen.patch.yml)

### 四卡 Turbo

GPU 0、1、6、7 空闲时，可用 Turbo 加快长上下文和子 Agent 任务。Turbo 使用 TP4 CUDA
Graph，与默认共享 `tp2x2` 的 GPU 错开。GPU 有冲突时启动命令会提示占用。
已有单用户服务时，等在途任务结束，执行 `./scripts/serve_qwen.sh stop` 后再启动。

```bash
./scripts/serve_qwen.sh start turbo
./scripts/serve_qwen.sh status
```

`status` 显示 Turbo、TP4、GPU、262144 总窗口和 16384 输出上限。就绪后，到项目目录
按上面的方式运行 `dsh_qwen.sh`，继续使用「Qwen 本地 256K」。
切回两卡默认配置用 `./scripts/serve_qwen.sh restart graph`。用完执行
`./scripts/serve_qwen.sh stop`。 [Turbo 实测](docs/experiments.md#单用户-turbo)

### 百万上下文

需要处理超出 256K 的工作时，使用独立的 TP4 YaRN 实例。启动前确认 GPU 0、1、2、3 空闲。
此配置与日常单用户、Turbo 和默认共享拓扑有 GPU 重叠。先在各自的 `status` 中查看状态，
待在途工作结束后再操作需要切换的服务。

```bash
cd /mnt/data2/yxj/LLM_infer
./scripts/serve_qwen.sh --long start
./scripts/serve_qwen.sh --long status
./scripts/serve_qwen.sh --long health
```

看到 `qwen3.8-27b-fp8-1m` 和 `1000000 tokens` 后，进入实际工作目录启动 DSH。

```bash
cd /path/to/your/project
/mnt/data2/yxj/LLM_infer/scripts/dsh_qwen.sh --long
```

在模型菜单选「Qwen 本地 1M」。一百万是总预算，包含工具、历史与输出。普通子 Agent 使用 64K。
此模式同时容纳一条运行请求和三条等待请求。为输出留出 16,384 tokens 时，模板化后的输入
最多 983,616 tokens。该满窗样本冷测首 token 约 7 分钟、全程约 13 分钟。原样重放命中前缀后，
首 token 约 3 秒、全程约 6 分钟。调整或压缩历史可能重新预填充。
[长输出实测](docs/experiments/long-context-output.md#百万窗口的长输出与六轮开发)

查看日志和显存用 `./scripts/serve_qwen.sh --long logs -f`、`./scripts/serve_qwen.sh --long gpu`。
用完执行 `./scripts/serve_qwen.sh --long stop`。切回 256K 时再执行日常的 `./scripts/serve_qwen.sh start`。
[1M 配置](configs/vllm-long.yaml) · [实测与复现](docs/experiments/inference-optimization.md#qwen-百万上下文)

## DeepSeek V4.1 Flash

模型 ID 为 `deepseek-v4.1-flash-1017`。一台服务器上用八张 A100 按需运行，启动前查看 Qwen
单用户、1M 和共享服务的状态，等任务完成后停掉占卡的自有服务。用 `nvidia-smi` 确认八卡空闲。
启动器检查至少 320 GiB 可用 RAM，为权重加载和 Engram Offload 留出空间。

```bash
cd /mnt/data2/yxj/LLM_infer
./scripts/serve_qwen.sh --deepseek start
./scripts/serve_qwen.sh --deepseek status
```

真实权重加载通常约 3–5 分钟。在 `status` 显示就绪后执行 `./scripts/serve_qwen.sh --deepseek health`。
到要工作的目录运行 `/mnt/data2/yxj/LLM_infer/scripts/dsh_qwen.sh --deepseek`，选择「DeepSeek V4.1
Flash 本地」。主路由总预算 1,048,576、日常输出 8192，普通子任务为 64K 总窗口、4096 输出预算。

| 操作 | 命令 |
| --- | --- |
| 日常 Graph | `./scripts/serve_qwen.sh --deepseek start` |
| 单用户 Turbo，启用 DSpark | `./scripts/serve_qwen.sh --deepseek start turbo` |
| 切换到 Eager 或切回 Graph | `./scripts/serve_qwen.sh --deepseek restart eager` 或 `./scripts/serve_qwen.sh --deepseek restart graph` |
| 跟踪日志或检查显存 | `./scripts/serve_qwen.sh --deepseek logs -f` 或 `./scripts/serve_qwen.sh --deepseek gpu` |
| 停止并释放八卡 | `./scripts/serve_qwen.sh --deepseek stop` |

切换前等在途请求和子任务结束。满窗冷测实际用 1,032,192 输入加 16,384 输出，Graph 和 Turbo 的
首 token 都约 59 秒，整条请求分别约 185 秒和 99 秒。Turbo 的近满窗审计曾出现约 0.92 秒的
流式停顿。用完后先停止 DeepSeek，再执行原来的 Qwen 启动命令恢复所需模式。
[DeepSeek 配置](configs/vllm-deepseek.yaml) · [运行时与历史实验](docs/experiments/deepseek-v41-flash.md) ·
[长输出实测](docs/experiments/long-context-output.md#百万窗口的长输出与六轮开发)

### DeepSeek 共享网关

先确认八卡空闲。共享模式加载同一份权重，用纯 Decode Graph 和两个同时推理席位。
网关独立管理个人密钥，每人最多两条在途请求，全局最多八条，排队上限 120 秒。
日常建议同时两位用户进行持续任务。仓库提供的远程 DSH preset 允许一个活动子 Agent。
使用桌面版时也从一个子 Agent 开始，大批长文档尽量错开。

```bash
./scripts/serve_cluster.sh --deepseek start
./scripts/serve_cluster.sh --deepseek status
./scripts/serve_cluster.sh --deepseek keys add student01
```

在可信渠道将个人密钥交给对应用户。查看日志用 `./scripts/serve_cluster.sh --deepseek logs node-0 -f`，
查看显存用 `./scripts/serve_cluster.sh --deepseek gpu`。状态中运行和排队均归零后执行
`./scripts/serve_cluster.sh --deepseek stop`。网关仅在本机回环地址监听，Windows 通过 SSH 隧道连接。
[共享配置](configs/cluster-deepseek.yaml) · [对照实测](docs/experiments/deepseek-v41-flash.md)

## 课题组共享服务

日常 4～6 位活跃用户采用 `tp2x2`，GPU 2、3 和 4、5 各运行一个副本。
`start` 使用这一默认拓扑并等实例就绪。为每个用户单独签发密钥，
`keys add` 只在签发时显示密钥。使用课题组认可的私密渠道转交。

```bash
cd /mnt/data2/yxj/LLM_infer
./scripts/serve_cluster.sh start
./scripts/serve_cluster.sh status
./scripts/serve_cluster.sh keys add student-a
```

每副本有 4 条执行席位，个人默认最多 3 条在途，网关合计最多 18 条在途，均含等待中的请求。
如需给另一个账号较低上限，可用 `keys add student-b --parallel 2`。

| 操作 | 项目根目录命令 |
| --- | --- |
| 查看队列、就绪实例及卡号 | `./scripts/serve_cluster.sh status` |
| 获取分流和限流计数 | `./scripts/serve_cluster.sh status --json` |
| 查看显存和利用率 | `./scripts/serve_cluster.sh gpu` |
| 查看网关或实例日志 | `./scripts/serve_cluster.sh logs -f` 或 `./scripts/serve_cluster.sh logs node-0 -f` |
| 查看账号和用量 | `./scripts/serve_cluster.sh keys list` 或 `./scripts/serve_cluster.sh usage student-a` |
| 禁用和启用个人密钥 | `./scripts/serve_cluster.sh keys disable student-a` 或 `./scripts/serve_cluster.sh keys enable student-a` |
| 轮换并显示新密钥 | `./scripts/serve_cluster.sh keys rotate student-a` |
| 停止共享网关和实例 | `./scripts/serve_cluster.sh stop` |

禁用或轮换立即影响新请求，已排队的请求在取得席位时重新校验，已经开始的生成按原超时收尾。
SQLite 保存密钥散列与发放账号的汇总计数。常规日志仅用来观察运行状态，流式取消的用量按已收到的
usage 统计。会话优先复用原实例，拥堵时允许回退，前缀缓存按用户隔离。

两位用户经常同时跑多 Agent，或八条执行席位反复占满且出现等待时，可切到 `tp2x3`。
它在 GPU 6、7 加一个副本。确认这两张卡空闲，且 `status` 显示执行与排队均为 0，再切换。

```bash
./scripts/serve_cluster.sh stop
./scripts/serve_cluster.sh start tp2x3
./scripts/serve_cluster.sh status
```

高峰结束后，按相同步骤停服并用 `start tp2x2` 切回日常。
集中处理 192K 台账一类长作业时，八卡都空闲可用 `start tp4x2` 开专场。
这个拓扑占用单用户服务默认的 GPU 0、1。各拓扑共用地址和个人密钥。
主 Agent 与两个普通子 Agent 同时推理时占用个人的三条在途额度。高峰时按需选 16K 路由，
并错开超长冷输入和大篇幅生成。共享服务由 tmux 托管。
[cluster.yaml](configs/cluster.yaml) · [长输出与真实 Agent 实测](docs/experiments/gpu-topology.md#16k-预算下的正式拓扑选型)

## Windows 接入

DSH 在 Windows 项目目录中读取、修改文件并调用本机 Shell，模型推理在 A100 上完成。
推理会发送所需消息、工具定义、选中的文件内容或工具结果。每位组员使用自己的 VPN、SSH 权限和个人密钥。

### 打开 SSH 隧道

通过 iNode 连接校园 VPN 后，在 PowerShell 中使用平时登录 A100 的 SSH 别名或 `用户@主机`，
沿用已有跳板机、端口和身份文件配置。

```powershell
$SshTarget = '你的A100-SSH别名'
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18050:127.0.0.1:18050 $SshTarget
```

保持隧道窗口开启。左边的 `18050` 是 Windows 端口。若本地端口已占用，可把左边改为
`28050`，并在以下命令中使用 `http://127.0.0.1:28050/v1`。右边的 `18050` 对应服务器网关。

### DeepSeek Harness 桌面版

在 Windows 的 DeepSeek Harness 中打开「设置 → 模型 → 添加模型提供商」，选择「自定义模型 API」。
共享服务经上述 SSH 隧道接入，填写以下字段并保存。[Harness 模型配置](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.zh.md#添加自定义模型-api)

| 字段 | 共享 Qwen |
| --- | --- |
| Provider ID | `qwen-a100`，已有远程配置可继续使用它原来的 ID |
| Base URL | `http://127.0.0.1:18050/v1` |
| 协议 | OpenAI Chat Completions（`openai-completions`） |
| API Key | 服务管理员通过共享网关签发的个人密钥 |
| 模型 ID | `qwen3.8-27b-fp8` |
| 上下文与输出 | `262144`，日常输出预算 `8192`，按需设为 `16384` |

新建会话，在输入框右下角的模型选择器选远程 Qwen。原有在线 DeepSeek 仍可在选择器中使用。
如果连接的是自己的四卡 Turbo，SSH 转发的服务器端口及 Base URL 改用 `18038`，
API Key 用该单用户实例的密钥。日常服务和 Turbo 使用同一个模型 ID。

若服务器已启动百万上下文，用同一个 SSH 别名打开独立隧道。

```powershell
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18039:127.0.0.1:18039 $SshTarget
```

新增自定义提供商，Base URL 填 `http://127.0.0.1:18039/v1`，模型 ID 填 `qwen3.8-27b-fp8-1m`，
窗口填 `1000000`，输出预算可从 `8192` 开始，密钥用单用户实例的密钥。
长流式请求需要客户端允许超过五分钟的预填充等待，服务器和 Windows 的验收范围见[实验总览](docs/experiments.md#网络与客户端验收)。

若服务器启动的是 DeepSeek V4.1 Flash 单用户服务，另外打开一个 PowerShell 窗口并沿用同一个 SSH 别名。

```powershell
$SshTarget = '你的A100-SSH别名'
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18042:127.0.0.1:18042 $SshTarget
```

在桌面版新增自定义模型提供商，建议 ID 为 `deepseek-flash-a100`。Base URL 填 `http://127.0.0.1:18042/v1`，
选 OpenAI Chat Completions，填单用户密钥（服务器 `~/.config/llm-infer/deepseek-v41-api.key`），
模型 ID 填 `deepseek-v4.1-flash-1017`，总窗口填 `1048576`，输出预算从 `8192` 开始，输入类型选择文本。
在新会话右下角选相应模型，先用默认思考配置确认流式回答，再用下方临时项目验收工具和代码修改。
已有远程 Qwen 和在线 DeepSeek 仍在各自菜单项中。桌面端连通、工具、推理档位和长会话需在 Windows 验收。
[桌面端自定义提供商字段](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.zh.md#添加自定义模型-api)

连接 DeepSeek 共享网关时，用下面的隧道和管理员签发的个人密钥。模型 ID、协议和窗口和上面的单用户入口相同。
若同时保留两套接入配置，共享提供商可命名为 `deepseek-flash-shared` 并将 Base URL 填为 `http://127.0.0.1:18052/v1`。

```powershell
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:18052:127.0.0.1:18052 $SshTarget
```

### 可选 DSH 终端客户端

本机需要 `dsh`、`dsh-tui` profile、Node.js 和 Python 3。服务器验收版本是 DSH `0.1.5-rc.1`
和 TUI `0.14.0`。可用 `dsh --version` 和 `node --version` 核对，TUI 版本见状态栏。
复制启动文件与 `vllm.yaml` 并安装 PyYAML。已安装的客户端启用长输出时同样更新这四个文件。

```powershell
$SshTarget = '你的A100-SSH别名'
$ServerProject = '/mnt/data2/yxj/LLM_infer'
$QwenTools = Join-Path $HOME 'qwen-remote'
New-Item -ItemType Directory -Force -Path $QwenTools | Out-Null
foreach ($File in 'dsh_qwen_remote.py', 'dsh_qwen_config.py', 'dsh_qwen_limits.mjs') {
    scp.exe ('{0}:{1}/scripts/{2}' -f $SshTarget, $ServerProject, $File) $QwenTools
}
scp.exe ('{0}:{1}/configs/vllm.yaml' -f $SshTarget, $ServerProject) $QwenTools
py -3 -m pip install PyYAML
```

另开 PowerShell，在要工作的 Windows 项目目录启动。密钥交互输入时终端不回显，也可从
当前进程的 `QWEN_REMOTE_API_KEY` 读取。若本机的 Python 命令是 `python`，请用它代替 `py -3`。

```powershell
$QwenTools = Join-Path $HOME 'qwen-remote'
Set-Location 'C:\path\to\your\project'
py -3 "$QwenTools\dsh_qwen_remote.py" --base-url 'http://127.0.0.1:18050/v1'
```

运行 `/model`，选「Qwen 远程 256K」。状态栏应显示模型 ID 和「远程 Qwen 工作」。
远程 provider 为 `qwen-remote`，协议为 `openai-completions`。原有线上 DeepSeek 可通过模型菜单切换，
切换前按工作区内容决定是否开新会话。直接运行 `dsh-tui` 会读取原启动配置。启动器支持
`--dump-config` 预览配置、`--config` 指定另一个配置文件，并可用 `--dsh` 指定本机 DSH 入口。

### 检查 API 或流式输出

在隧道开启时，用 PowerShell 确认 `/models` 返回 `qwen3.8-27b-fp8` 和 `max_model_len: 262144`，
再发一条短请求。可用错误密钥确认 HTTP 401。仅检查非流式时，用完执行 `Remove-Variable Key, Headers`。

```powershell
$Base = 'http://127.0.0.1:18050/v1'
$Key = [Net.NetworkCredential]::new('', (Read-Host '个人 Qwen API Key' -AsSecureString)).Password
$Headers = @{ Authorization = "Bearer $Key" }
Invoke-RestMethod -Uri "$Base/models" -Headers $Headers | ConvertTo-Json -Depth 6
$Body = @{
    model = 'qwen3.8-27b-fp8'
    messages = @(@{ role = 'user'; content = '请回复 VPN 隧道连通' })
    max_tokens = 64
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 8 -Compress
$Reply = Invoke-RestMethod -Uri "$Base/chat/completions" -Headers $Headers -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($Body))
$Reply.choices[0].message.content
```

<details>
<summary>在同一窗口观察 SSE 的 data 帧和 [DONE]</summary>

```powershell
Add-Type -AssemblyName System.Net.Http
$Handler = [Net.Http.HttpClientHandler]::new()
$Handler.UseProxy = $false
$Http = [Net.Http.HttpClient]::new($Handler)
$Http.DefaultRequestHeaders.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $Key)
$StreamBody = $Body | ConvertFrom-Json
$StreamBody | Add-Member -NotePropertyName stream -NotePropertyValue $true
$Req = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, "$Base/chat/completions")
$Req.Content = [Net.Http.StringContent]::new(($StreamBody | ConvertTo-Json -Depth 8 -Compress), [Text.Encoding]::UTF8, 'application/json')
try {
    $Res = $Http.SendAsync($Req, [Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    try {
        $null = $Res.EnsureSuccessStatusCode()
        $Reader = [IO.StreamReader]::new($Res.Content.ReadAsStreamAsync().GetAwaiter().GetResult())
        try {
            while ($null -ne ($Line = $Reader.ReadLine())) { if ($Line) { $Line } }
        } finally { $Reader.Dispose() }
    } finally { $Res.Dispose() }
} finally {
    $Req.Dispose()
    $Http.Dispose()
    Remove-Variable Key, Headers
}
```

</details>

### 在 Windows 临时项目验收

把下面的测试放在临时目录。先让 DSH 并行派两个普通子 Agent，分别读取实现与测试。
主 Agent 运行 `py -3 -B -m unittest -v`，仅修改 `billing.py`，重跑测试并在同一会话总结。
可再用四档 `/effort` 问同一道小题，并测试取消一个子任务后另一个仍能返回。

<details>
<summary>生成预设了减法问题的测试项目</summary>

```powershell
$QwenTools = Join-Path $HOME 'qwen-remote'
$Demo = Join-Path ([IO.Path]::GetTempPath()) ('qwen-dsh-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $Demo | Out-Null
Set-Location $Demo
@'
def discounted(cents, off):
    return cents + off
'@ | Set-Content -Encoding Ascii .\billing.py
@'
import unittest
from billing import discounted

class BillingTest(unittest.TestCase):
    def test_discount(self):
        self.assertEqual(discounted(500, 50), 450)
'@ | Set-Content -Encoding Ascii .\test_billing.py
py -3 "$QwenTools\dsh_qwen_remote.py" --base-url 'http://127.0.0.1:18050/v1'
```

</details>

### 校园 VPN 私网直连

当前入口是 VPN 上的 SSH 隧道。若学校提供获批的私网 HTTPS API，连 iNode 后可用
`Test-NetConnection -ComputerName '获批的校园私网主机名或IP' -Port 443` 检查，
再换成其 HTTPS Base URL 验收。服务器网关绑定 `127.0.0.1:18050`，探测私网地址
`192.168.2.187:18050` 无法判断 VPN 是否拦截端口。获批的反代可按需发布
`GET /v1/models`、`POST /v1/chat/completions` 和 `POST /v1/responses`，
保留 Authorization、关闭 SSE 缓冲，并采用学校要求的 TLS、访问控制和流式超时。
[网络验收记录](docs/experiments.md#网络与客户端验收)

## 让 DSH 并行工作

本地与远程工作 preset 沿用 DSH 的文件工具、Shell 和审批。主路由和子任务的预算如下。

| 用途 | 本地或远程路由 | DSH 窗口 | 每次输出上限 |
| --- | --- | ---: | ---: |
| 日常主 Agent | `qwen-local` / `qwen-remote` | 262144 | 8192 |
| 长报告或长代码 | `qwen-local-long` / `qwen-remote-long` | 262144 | 16384 |
| 普通 Spawn | `subagent` | 65536 | 4096 |
| 大型独立任务 | `subagent_large` | 262144 | 16384 |
| 继承已完成的父历史 | `subagent_fork` | 262144 | 8192 |

本地 preset 最多 3 个活动子 Agent，远程最多 2 个，嵌套深度均为 1。达到上限时，等当前子任务结束后再派。
单用户服务有 4 条执行席位、8 条在途席位。Fork 继承已完成的父历史，适合依赖前文的子任务。
例如「请并行检查调用链和测试，各自返回结论和文件路径，由主 Agent 汇总」。
普通子任务用 `interrupt_agent` 中止，一次性后台 Fork 用 `job_kill`。
主路由与普通子任务在窗口约 90% 与 85% 开始压缩，可用 `/tokens` 查看。

`/effort off` 关闭显式思考，Low、Medium、High 分别映射 `low`、`medium`、`xhigh`。

### 按需使用长输出

报告或代码确实需要更长正文时，用 `/model` 切到「Qwen 本地长输出」或「Qwen 远程长输出」。
大型独立委派可要求 Agent 使用 `subagent_large`。完成后在模型菜单切回日常 256K 路由。
窗口包括系统提示、历史、工具和输出。思考、工具调用与正文共用本轮输出预算。
日常 256K 窗口给 16K 输出留满空间时，模板化后的输入最多 245760 tokens。
多文件改动可以分步用工具编辑和验收。

服务器下次启动时从 [vllm.yaml](configs/vllm.yaml) 读取 16384-token 上限。
本地 DSH 使用活动实例的配置，远程 DSH 从共享网关经过鉴权的 `/v1/models` 读取
`max_output_tokens`。旧网关或仍是 8K 的实例会沿用 8K 路由。部署新配置后重开 DSH 即可看到长输出。
需要回滚至 8K 时，把 `override-generation-config.max_new_tokens` 改回 8192，
待在途请求结束后重新启停对应服务。

直接调 API 时，Chat Completions 用 `max_completion_tokens` 或兼容字段 `max_tokens`，
两者同时提供时取前者。Responses 用 `max_output_tokens`。省略时 vLLM 的默认上界为 16384，
实际生成可以提前结束。实际可用量还受输入后的剩余窗口限制。共享网关的排队限时 45 秒，
上游推理限时 600 秒。生成到上限会分别报告 `finish_reason=length` 或不完整的 Responses。
32K 输出只在隔离实例验收。[输出预算实测](docs/experiments.md#长上下文与输出预算)

## 可选 Codex CLI 接入

服务器回环测试用 Codex CLI `0.166.0` 完成了临时文件读取与 Shell 工具回传。
复制以下配置到 Windows 用户目录的 `.codex/qwen-remote.config.toml`，使用自定义 Codex 配置目录时放到该目录。
该 profile 使用无状态 Responses 和普通客户端工具。
[配置字段参考](https://learn.chatgpt.com/docs/config-file/config-reference)

<details>
<summary>查看 Codex profile 和启动命令</summary>

```toml
model = "qwen3.8-27b-fp8"
model_provider = "qwen-remote"
model_context_window = 262144
model_auto_compact_token_limit = 235929
model_reasoning_effort = "low"
web_search = "disabled"

[model_providers.qwen-remote]
name = "Remote Qwen"
base_url = "http://127.0.0.1:18050/v1"
env_key = "QWEN_REMOTE_API_KEY"
wire_api = "responses"

[features]
apps = false
plugins = false
multi_agent = false
image_generation = false
```

保持隧道开启，在本机项目目录启动。

```powershell
$env:QWEN_REMOTE_API_KEY = [Net.NetworkCredential]::new('', (Read-Host '个人 Qwen API Key' -AsSecureString)).Password
try { codex --profile qwen-remote } finally { Remove-Item Env:QWEN_REMOTE_API_KEY }
```

</details>

## 故障排查

| 现象 | 检查 |
| --- | --- |
| 连接失败或超时 | 先核对 iNode、SSH 隧道、本地 Base URL 与服务器 `status`。共享网关可用 `logs -f` 看错误。 |
| HTTP 401 | 共享网关检查个人密钥是否启用或已轮换。直连单用户服务检查 `~/.config/llm-infer/qwen-api.key`，文件权限为 `0600`。 |
| HTTP 429 | 个人在途席位已满，等请求结束或取消闲置子任务。 |
| HTTP 503 | 单用户服务检查在途上限。共享网关用 `status --json` 检查总在途、45 秒排队时限和实例健康。 |
| HTTP 504 或流内超时 | 推理超过等待上限，检查可用实例和请求上下文。 |
| HTTP 400 超窗口 | 给生成预留空间，或在 DSH 用 `/compact` 摘要会话。主路由应显示 262144 tokens。 |
| GPU 忙或端口冲突 | 按 `start` 提示，用 `gpu`、`status` 核对所选 GPU 和现有服务。 |

## 实验与基准

[实验总览](docs/experiments.md) 汇总推荐配置、实测结果及待验证事项，并索引详细报告与原始数据。
[Qwen 四卡引擎对照](docs/experiments/qwen-engine-comparison.md) 记录 vLLM 与 SGLang 的隔离环境、实验矩阵和复现命令。
[配置归档](configs/archive/README.md) 保存复现实验所需的历史参数。
