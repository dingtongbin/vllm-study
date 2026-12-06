# transformers 安装与模型下载

## 学习目标

- 区分 `transformers` 代码库与模型权重，理解为什么两者要分别安装和下载。
- 从 GitHub 安装指定版本的 `transformers`，或用可编辑模式阅读源码。
- 配置 Hugging Face 镜像，使用 `hf download` 下载权重。
- 使用 ModelScope 作为备用下载源。
- 校验本地模型目录，使用 `local_files_only=True` 离线加载。
- 根据 401、404、超时、缺文件、缺 PyTorch 等报错定位问题。

## 库与权重的区别

`transformers` 是代码库，包含模型结构、配置解析、分词器接口和生成逻辑。模型权重是训练得到的数值文件，体积从几 GB 到几百 GB，单独存放在模型仓库中。

| 内容 | 来源 | 典型大小 | 是否随库安装 |
|---|---|---|---|
| `transformers` 代码 | PyPI 或 GitHub | 几十 MB | 是 |
| 模型配置 `config.json` | 模型仓库 | 几 KB | 否 |
| 分词器文件 | 模型仓库 | 几 MB | 否 |
| 权重 `*.safetensors` | 模型仓库 | 几 GB 到几百 GB | 否 |

只安装库、不下载权重时，可以读源码、跑单元测试，但不能加载预训练模型。只下载权重、不安装库时，可以用其他框架加载，但不能用 `AutoModelForCausalLM`。

## 从 GitHub 安装

安装最新主分支：

```bash
python -m pip install "git+https://github.com/huggingface/transformers.git"
```

来源：Hugging Face 官方安装文档的源码安装方式。`git+https://` 让 pip 先克隆仓库，再执行 `pip install`。命令需要系统已安装 Git，可用 `git --version` 验证。

安装指定版本：

```bash
python -m pip install "git+https://github.com/huggingface/transformers.git@v4.46.0"
```

`@v4.46.0` 是 Git 标签，标签名必须真实存在。写错会报 `Could not find a version` 或 `git exited with error code 128`。到 <https://github.com/huggingface/transformers/tags> 查可用标签。

克隆后可编辑安装：

```bash
git clone https://github.com/huggingface/transformers.git
cd transformers
python -m pip install -e .
```

`-e` 表示可编辑安装（editable install）。pip 不复制源码，而是在 `site-packages` 中放一个指向当前目录的链接。修改源码后立即生效，适合打断点和读实现。代价是不能删除或移动克隆目录，切换分支后依赖可能变化，需要重新安装。

`transformers` 本身不包含 PyTorch。加载模型前需要安装与 CUDA 版本匹配的 PyTorch。CPU 版本：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

CUDA 版本到 <https://pytorch.org/get-started/locally/> 选择对应命令。验证：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import transformers; print(transformers.__version__)"
```

CPU 环境第二项输出 `False`；从主分支安装时版本号可能带 `dev0`，例如 `4.47.0.dev0`。

## 镜像下载权重

PowerShell 当前会话设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

Linux / macOS：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

设置后，`hf download` 和 `from_pretrained` 都会把请求发到镜像。镜像地址可能变化或失效，使用前先确认站点可用。

安装命令行工具并下载：

```bash
python -m pip install -U huggingface_hub
hf download meta-llama/Llama-3.2-1B --local-dir ./models/llama-3.2-1b
```

`hf` 是 `huggingface_hub` 提供的新命令行工具。旧版命令是 `huggingface-cli download`，仍然可用但已不推荐。只下载必要文件：

```bash
hf download meta-llama/Llama-3.2-1B --local-dir ./models/llama-3.2-1b --include "*.json" "*.safetensors"
```

权重通常以 `model.safetensors` 或 `model-00001-of-00004.safetensors` 分片形式存在，分片必须全部下载。下载前用 `--dry-run` 列出文件总大小，不真正下载：

```bash
hf download meta-llama/Llama-3.2-1B --dry-run
```

Llama 等模型需要先在模型页面同意许可协议，再登录：

```bash
hf auth login
```

按提示在浏览器中授权，或粘贴 access token。也可以设置 `HF_TOKEN` 环境变量。Token 不要写进代码仓库。401 和 403 都可能是许可未同意或 token 无权限。

## 使用 ModelScope

ModelScope 是国内的模型托管平台，模型 id 与 Hugging Face 不同，需要到站点上查找对应仓库。

```bash
python -m pip install modelscope
modelscope download --model LLM-Research/Llama-3.2-1B --local_dir ./models/llama-3.2-1b
```

`--model` 是 ModelScope 的模型 id，`--local_dir` 是本地目录。下载完成后目录中通常包含 `config.json`、`tokenizer.json`、`configuration.json` 和权重文件。ModelScope 可能额外生成 `configuration.json`，加载时以 `config.json` 为准。如果模型 id 不存在，会报 `Model not found`，不要直接把 Hugging Face 的 `meta-llama/...` 填到 `--model`。

## 校验本地目录

一个完整的因果语言模型目录至少包含 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` 和 `model.safetensors`。分片权重还会有 `model.safetensors.index.json` 和多个 `model-0000x-of-0000y.safetensors` 文件。索引文件记录每个参数在哪个分片，缺少任意一个分片，加载时会报找不到 tensor 或文件。

检查文件是否存在并统计大小：

```python
from pathlib import Path

root = Path("./models/llama-3.2-1b")
required = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]

for name in required:
    print(name, (root / name).exists())

total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
print(f"total {total / 1e9:.2f} GB")
```

`total` 应该与模型规模相符。1B fp16 约 2.5GB，7B fp16 约 14GB。如果只有几百 MB，说明下载中断或只下载了部分文件。

## 离线加载

权重下载到本地后，按路径加载，不访问网络：

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

path = "./models/llama-3.2-1b"

tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path,
    local_files_only=True,
    device_map="auto",
)
```

`path` 是包含 `config.json` 和权重的本地目录；`local_files_only=True` 表示只读本地文件，不向 Hub 发请求；`device_map="auto"` 自动把层放到可用 GPU 或 CPU，需要 `accelerate`。显存不足时可以显式指定 `device_map="cpu"` 做小模型测试。

除了 `local_files_only`，还可以设置环境变量：

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
```

这两个变量对当前终端会话生效。设置后，任何尝试访问 Hub 的调用都会直接使用缓存或报错，不会等待网络超时。

`from_pretrained` 默认可能用 fp32 加载，7B 模型会占约 28GB。显式指定精度可以减半：

```python
model = AutoModelForCausalLM.from_pretrained(
    path,
    local_files_only=True,
    device_map="auto",
    torch_dtype="auto",
)
```

`torch_dtype="auto"` 读取 `config.json` 中的 `torch_dtype`，通常得到 fp16 或 bf16。`transformers` 5.x 把参数名改为 `dtype`；如果报 `unexpected keyword argument 'torch_dtype'`，换成 `dtype="auto"`。

## 下载时间估算

**定义 1.1（下载时间）** 文件大小为 `S` 字节，有效下载速率为 `R` 字节/秒：

```
t = S / R
```

来源：速率等于总量除以时间，移项得到时间。`S` 是总字节数，`R` 是有效下载速率，`t` 是秒。

**例 1.1** 7B 模型 fp16 权重约 14GB，下载速率 10MB/s：

```
t = 14 × 10^9 / (10 × 10^6) = 1400 s = 23.3 分钟
```

如果速率只有 2MB/s，需要约 116.7 分钟。下载前用 `--dry-run` 看总大小，再按实际速率估算。

## 代码实现

下面的脚本检查本地模型目录，列出文件大小，并在文件齐全时用离线模式加载分词器。它不依赖网络。

```python
from pathlib import Path

root = Path("./models/llama-3.2-1b")   # 本地模型目录
required = [                            # 加载所需的最小文件集合
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]

missing = [name for name in required if not (root / name).exists()]
if missing:
    print("缺少文件:", ", ".join(missing))
else:
    print("必要文件齐全")

total = 0
for p in root.rglob("*"):               # 递归遍历目录
    if p.is_file():
        total += p.stat().st_size       # 累加文件字节数
print(f"目录大小: {total / 1e9:.2f} GB")

if not missing:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(root),
        local_files_only=True,          # 不访问网络
    )
    print("词表大小:", tokenizer.vocab_size)
```

逐行说明：

1. `Path` 创建路径对象；`required` 是加载分词器和模型配置至少需要的文件；列表推导式收集缺失文件。
2. `rglob("*")` 递归匹配所有文件；`is_file()` 排除目录，`stat().st_size` 取字节数，`total / 1e9` 换算成 GB。
3. 文件齐全时才导入 `AutoTokenizer`；`local_files_only=True` 强制离线，路径不存在时直接报错，不会回退到网络。

Llama 3.2 使用 128000 词表，Llama 2 使用 32000 词表。

## 常见错误

**1. 401 Unauthorized 或 403 Forbidden**：模型是受限仓库，或 token 没有权限。先在模型页面点击同意许可，再运行 `hf auth login`。确认 `HF_TOKEN` 属于有权限的账号，且没有多余空格。

**2. 404 Repository Not Found**：仓库 id 拼写错误、大小写错误，或模型已被删除。浏览器打开 `https://huggingface.co/<repo_id>` 确认页面存在。ModelScope 的 id 不能直接填到 Hugging Face 命令里。

**3. ConnectionError、Read timed out**：网络无法访问 Hub。设置 `HF_ENDPOINT` 镜像，或使用 ModelScope。慢速网络增大超时：`$env:HF_HUB_DOWNLOAD_TIMEOUT = "30"`。

**4. OSError: ... does not appear to have a file named config.json**：路径指向了错误的目录，或下载不完整。确认 `path` 是包含 `config.json` 的目录，不是它的父目录，也不是单个权重文件。

**5. 加载时报找不到某个 safetensors 分片**：分片没有下载全。查看 `model.safetensors.index.json` 中 `weight_map` 列出的所有文件名，逐个确认存在。重新运行 `hf download` 会补齐缺失文件。

**6. None of PyTorch, TensorFlow, or Flax have been found**：没有安装深度学习框架。安装 PyTorch：`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`。

**7. ImportError: cannot import name ... from transformers**：`transformers` 版本与模型或代码不匹配。打印版本，升级或降级到模型卡推荐的版本。从主分支安装的 `dev0` 版本可能包含未发布改动。

**8. 磁盘空间不足**：7B fp16 权重约 14GB，下载过程还需要临时空间。清理磁盘，或用 `--local-dir` 指向空间充足的盘。分片下载中断会留下不完整文件，重新下载前检查目录大小。

**9. local_files_only=True 仍然报找不到文件**：本地目录不完整，或路径是相对路径而当前工作目录不对。改用绝对路径，并先运行校验脚本。`local_files_only=True` 不会回退到网络，缺文件就直接失败。

**10. torch_dtype 报 unexpected keyword argument**：`transformers` 5.x 改用 `dtype`。把 `torch_dtype="auto"` 改成 `dtype="auto"`。

## 练习

<Quiz question="为什么安装了 transformers 库之后还需要单独下载模型权重？" :keywords="['代码', '权重']">

`transformers` 代码库只包含模型结构、配置解析和加载逻辑，权重是训练得到的大量数值，体积从几 GB 到几百 GB，单独存放在模型仓库中。安装代码库不会自动下载权重。

</Quiz>

<Choice
  question="7B 模型 fp16 权重在 10MB/s 的速率下大约需要下载多久？"
  :options="['2.3 分钟', '23.3 分钟', '2.3 小时', '23.3 小时']"
  :answer="1"
  explain="14GB 除以 10MB/s 等于 1400 秒，约 23.3 分钟。"
/>

<CodeRunner
  title="估算 7B 模型 fp16 的权重大小"
  :height="180"
  expected="14.0 GB"
  hint="参数量乘每参数字节数，再除以 1e9"
  code="params, bpe = 7e9, 2&#10;size = params * bpe / 1e9&#10;print(f'{size:.1f} GB')"
/>

## 下一节

→ [Llama 源码（上）](/transformer/llama-1)
