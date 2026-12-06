# 环境准备

## 学习目标

- 在 Windows、macOS 或 Linux 上安装 Python 3.11 及以上版本。
- 创建并激活虚拟环境，确认 `python` 指向虚拟环境内的解释器。
- 安装 NumPy，运行验证脚本，读懂每一行输出。
- 估算模型权重和依赖占用的磁盘空间。
- 根据报错信息定位 PATH、执行策略、pip、SSL、Python 版本和路径问题。

## 两种运行方式

课程中的代码题可以直接在浏览器里运行，也可以在本机运行。

| 方式 | 优点 | 限制 |
|---|---|---|
| 浏览器 | 不安装软件，NumPy 已预装，适合做练习 | 不能访问本地文件，不能装任意包，不能测 GPU |
| 本机 | 可以使用文件、真实模型、GPU 和调试器 | 需要安装 Python、虚拟环境和依赖 |

浏览器运行使用 Pyodide 提供的 Python 3.12。首次运行需要下载约 10 MB 的运行时，之后由浏览器缓存。本机环境推荐 Python 3.12；3.13 和 3.14 也能运行纯 Python，但部分科学计算包和深度学习包可能还没有预编译轮子。

## 安装 Python

Windows 打开 PowerShell，运行：

```powershell
where python
py -0p
```

`where python` 列出 PATH 中所有 `python.exe`，`py -0p` 列出 py launcher 管理的版本。macOS 或 Linux 运行 `python3 --version` 和 `which python3`。要求 `Python 3.11.x` 或更高。

Windows 安装步骤：

1. 打开 <https://www.python.org/downloads/>，下载 Python 3.12 的 Windows installer。
2. 运行安装程序，勾选 `Add python.exe to PATH`。
3. 选择 `Install Now`，或选择 `Customize installation` 并保留 `pip`、`tcl/tk`、`py launcher`。
4. 安装完成后关闭并重新打开 PowerShell，让 PATH 生效。

验证：

```powershell
python --version
```

预期输出类似 `Python 3.12.8`。如果 `python` 打开 Microsoft Store，说明系统的应用执行别名抢先拦截了命令。打开“设置 → 应用 → 高级应用设置 → 应用执行别名”，关闭 `python.exe` 和 `python3.exe` 的别名，再重新打开终端。

macOS 可以使用官方 installer 或 Homebrew：

```bash
brew install python@3.12
python3.12 --version
```

Debian 或 Ubuntu：

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv python3-pip
python3.12 --version
```

## 创建虚拟环境

**定义 1.1（虚拟环境）** 一个独立的 Python 解释器和 `site-packages` 目录，项目的依赖装在里面，不污染系统 Python。

来源：Python 标准库 `venv` 模块。`python -m venv` 会复制解释器、创建 `pyvenv.cfg` 和 `Scripts`（Windows）或 `bin`（Unix）目录。

选一个纯英文、无空格的路径。虚拟环境、模型目录、pip 缓存尽量放在英文路径，避免少数工具处理中文路径出错。

Windows：

```powershell
mkdir D:\code\vllm-lab
cd D:\code\vllm-lab
py -3.12 -m venv .venv
```

如果 `py` 不可用，改用 `python -m venv .venv`。macOS / Linux 用 `python3.12 -m venv .venv`。创建后目录结构如下：

```
vllm-lab/
  .venv/
    Scripts/        Windows
      python.exe
      pip.exe
      Activate.ps1
    bin/            macOS / Linux
      python
      pip
      activate
```

激活命令：

```powershell
.\.venv\Scripts\Activate.ps1        # PowerShell
.venv\Scripts\activate.bat          # cmd
source .venv/Scripts/activate        # Git Bash
source .venv/bin/activate            # macOS / Linux
```

激活后命令行前面会出现 `(.venv)`。验证解释器路径：

```powershell
python -c "import sys; print(sys.executable)"
```

预期输出指向项目内的 `.venv`，例如 `D:\code\vllm-lab\.venv\Scripts\python.exe`。如果输出仍是系统 Python，说明激活没有生效。可以直接使用绝对路径调用，不依赖激活：

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"
```

PowerShell 提示“无法加载文件 ...\Activate.ps1，因为在此系统上禁止运行脚本”时，执行一次：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

然后重新激活。`RemoteSigned` 允许本地脚本运行，从网络下载的脚本需要签名。不要使用 `Unrestricted`。

## 安装 NumPy

```powershell
python -m pip install --upgrade pip
python -m pip install numpy
```

国内网络较慢时使用镜像：

```powershell
python -m pip install numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
```

验证：

```powershell
python -c "import numpy; print(numpy.__version__)"
python -m pip check
```

第一条命令输出一个版本号，例如 `2.1.3`；第二条命令输出 `No broken requirements found.`。

## 磁盘空间估算

**定义 1.2（权重文件大小）** 参数量为 `P`、每个参数占 `b` 字节时：

```
Size ≈ P × b
```

来源：模型权重按参数逐个存储，每个参数占固定字节数。实际文件还包含少量元数据，通常可以忽略。`P` 是参数量，`b` 是每参数字节数，fp16 时 `b = 2`。

**例 1.1** 求 7B 模型 fp16 的权重文件大小。

解：`7 × 10^9 × 2 = 14 × 10^9 B ≈ 14 GB`。下载时通常需要约两倍空间：一份临时文件，一份解压后的文件。准备 30GB 以上空闲空间比较稳妥。70B fp16 约 140GB。

## 代码实现

在项目目录新建 `check_env.py`，内容如下：

```python
import sys
import numpy as np

print(sys.version.split()[0])          # Python 版本
print(np.__version__)                  # NumPy 版本
a = np.array([1.0, 2.0, 3.0])          # 一维数组
print(a.sum())                         # 求和
print(a.shape)                         # 形状
print(np.exp(0.0))                     # e 的 0 次方
```

运行：

```powershell
python check_env.py
```

预期输出：

```
3.12.8
2.1.3
6.0
(3,)
1.0
```

版本号可能不同，后三行必须是 `6.0`、`(3,)`、`1.0`。逐行说明：

1. `import sys` 导入 Python 运行时信息模块；`import numpy as np` 导入 NumPy 并起别名 `np`。
2. `sys.version.split()[0]` 取版本字符串的第一段，得到 `3.12.8`；`np.__version__` 是 NumPy 的版本号。
3. `np.array([1.0, 2.0, 3.0])` 创建 float64 一维数组；`a.sum()` 对三个元素求和，得到 `6.0`。
4. `a.shape` 返回元组 `(3,)`，表示长度为 3 的一维数组；`np.exp(0.0)` 计算 `e^0`，得到 `1.0`。

下面的版本在失败时以非零状态退出，适合放进脚本或 CI。`assert` 失败时抛出 `AssertionError`，后面的代码不会执行：

```python
import sys
import numpy as np

assert sys.version_info >= (3, 11), f'需要 Python 3.11 及以上，当前 {sys.version}'
assert np.__version__ >= '1.26', f'需要 NumPy 1.26 及以上，当前 {np.__version__}'

a = np.array([1.0, 2.0, 3.0])
assert a.sum() == 6.0
assert a.shape == (3,)
assert np.isclose(np.exp(0.0), 1.0)

print('Python', sys.version.split()[0])
print('NumPy', np.__version__)
print('环境检查通过')
```

`sys.version_info >= (3, 11)` 比较版本元组，避免字符串比较在 `3.9` 和 `3.10` 上出错。`np.isclose` 比较浮点数，避免直接用 `==` 比较 `1.0` 的误差。生产脚本可以用 `packaging.version` 替代字符串比较。

## 可选工具

VS Code：安装 Python 扩展，按 `Ctrl+Shift+P` 运行 `Python: Select Interpreter`，选择 `.venv\Scripts\python.exe`。底部解释器名称应显示 `.venv`。

Git：提交 PR 需要 Git。安装后运行：

```powershell
git --version
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
```

`user.name` 和 `user.email` 会写入每一次 commit，必须与 GitHub 账号可用邮箱一致。

## 常见错误

**1. 提示 python 不是内部或外部命令**：PATH 中没有 Python。重新安装并勾选 `Add python.exe to PATH`，或手动把 Python 安装目录和其 `Scripts` 目录加入 PATH，然后重新打开终端。

**2. 输入 python 打开 Microsoft Store**：Windows 应用执行别名拦截了 `python.exe`。关闭别名，或用 `py -3.12` 调用。

**3. 提示 py 不是内部或外部命令**：安装时没有勾选 py launcher。重新运行 installer，选择 Modify，勾选 `py launcher`；也可以直接用 `python -m venv .venv`。

**4. 无法加载 Activate.ps1**：PowerShell 执行策略限制。运行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，或直接用 `.venv\Scripts\python.exe` 调用解释器。

**5. 提示 pip 不是内部或外部命令**：pip 没有加入 PATH，或虚拟环境没有激活。改用 `python -m pip install numpy`，它明确使用当前解释器对应的 pip。

**6. 提示 SSL certificate verify failed**：公司代理、杀毒软件或系统证书导致。先确认系统时间正确，再尝试镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。仍失败时检查 `HTTP_PROXY`、`HTTPS_PROXY` 环境变量，或请网络管理员提供公司根证书。不要长期使用 `--trusted-host` 关闭校验。

**7. 提示 Could not find a version that satisfies the requirement**：常见原因是 Python 版本太新、网络被代理拦截或包名拼写错误。运行 `python --version`，如果是 3.14，换 3.12；再运行 `python -m pip install --upgrade pip` 更新 pip。

**8. 提示 Permission denied**：不要把包装到系统 Python。确认命令行前有 `(.venv)`，或使用 `python -m pip install --user`。Linux 上不要用 `sudo pip`。

**9. 装了 NumPy 但 import 失败，提示 DLL load failed**：Windows 缺少 Microsoft Visual C++ Redistributable，或安装的是 32 位 Python。安装最新的 VC++ Redistributable，并用 `python -c "import platform; print(platform.architecture())"` 确认输出包含 `64bit`。

**10. 多个 Python 版本混用**：症状是 `pip install` 成功，但运行时报 `ModuleNotFoundError`。依次运行 `where python`、`python -c "import sys; print(sys.executable)"`、`python -m pip --version`，三个结果应指向同一个环境。最彻底的修复是删除 `.venv`，用确定的解释器重新创建。

**11. 路径包含中文或空格**：少数编译工具和缓存路径处理不好。虚拟环境、模型目录、pip 缓存尽量放在 `D:\code\vllm-lab` 这类纯英文路径。

**12. 代理导致下载超时**：设置 `HTTP_PROXY` 和 `HTTPS_PROXY` 后重试，端口按实际代理软件填写。环境变量只对当前终端会话生效：

```powershell
$env:HTTP_PROXY = "http://127.0.0.1:7890"
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
python -m pip install numpy
```

## 练习

<Quiz question="为什么建议使用虚拟环境，而不是直接安装到系统 Python？" :keywords="['隔离', '依赖']">

虚拟环境把项目依赖与系统环境隔离。不同项目可能需要不同版本的库，装在系统环境里会互相覆盖，也可能破坏系统工具。虚拟环境还可以随项目目录一起删除，不留下残留。

</Quiz>

<Quiz question="验证 NumPy 是否安装成功，应运行哪条命令？" :keywords="['numpy']">

```bash
python -c "import numpy; print(numpy.__version__)"
```

只要能打印出版本号，就说明当前解释器可以导入 NumPy。

</Quiz>

<Choice
  question="7B 模型 fp16 的权重文件约占多少空间？"
  :options="['1.4 GB', '7 GB', '14 GB', '140 GB']"
  :answer="2"
  explain="7e9 个参数，每个 2 字节，共 14e9 字节，约 14 GB。"
/>

<CodeRunner
  title="验证 NumPy 求和"
  :height="180"
  expected="6.0"
  hint="创建数组后调用 sum"
  code="import numpy as np&#10;x = np.array([1.0, 2.0, 3.0])&#10;print(x.sum())"
/>

## 下一步

→ [使用说明](/start/how-to-study)
