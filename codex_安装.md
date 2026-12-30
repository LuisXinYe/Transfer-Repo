# 在断网昇腾服务器上安装 Codex CLI

> 依据 2026-12-28 在 node10 容器 `wx1265030_rsi_rl_1226` 实际装通的过程整理。
> 架构 aarch64(ARM),容器内无法登录 OpenAI,全部走本地 vLLM。

## 0. 前提与网络现状

| 项 | 值 |
|---|---|
| 架构 | `aarch64-unknown-linux-musl`(musl 静态链接,不吃容器 glibc 版本) |
| 已验证版本 | GitHub release `rust-v0.180.0` |
| 装到 | `/opt/codex/{codex,bwrap}` |
| 网络 | GitHub release 可下(需 `curl -k`),`git pull` 被代理 407 挡 |

公司 TLS 拦截代理用自签名证书,所以 `curl` 必须带 `-k`;**且不要加 `-f`** ——
首次请求常返回 4xx、重试即通,`-f` 会让它直接失败退出。

## 1. 取二进制

### 路径 A:容器内能访问 GitHub

```bash
mkdir -p /opt/codex && cd /opt/codex
V=rust-v0.180.0
for f in codex bwrap; do
  for i in 1 2 3; do
    curl -kL -o $f.tar.gz \
      "https://github.com/openai/codex/releases/download/$V/$f-aarch64-unknown-linux-musl.tar.gz" \
      && break
    sleep 3
  done
done
```

### 路径 B:完全断网,从外部传入

在有网的机器下载同样两个文件,然后 `scp` 进容器所在主机,再 `docker cp` 进去。

### 必做:验证下载的是不是真归档

错误页会被原样存成 `.tar.gz`,解压时才报错,所以下完立刻验:

```bash
cd /opt/codex
file codex.tar.gz bwrap.tar.gz          # 必须是 gzip compressed data
tar tzf codex.tar.gz | head             # 必须列出文件
tar tzf bwrap.tar.gz | head
```

`file` 报 `HTML document` 或 `ASCII text` 就是拿到错误页了,重下。

### 解压

```bash
cd /opt/codex
tar xzf codex.tar.gz && tar xzf bwrap.tar.gz
chmod +x codex bwrap
./codex --version
```

**release 里自带 `bwrap`**(bubblewrap,沙箱用),所以不必退化成
`--dangerously-bypass-approvals-and-sandbox`。

## 2. 起本地模型服务

Codex 通过 OpenAI 兼容接口说话,所以要一个 vLLM。以 Qwen3-14B 为例,占一张 die:

```bash
ASCEND_RT_VISIBLE_DEVICES=8 python -m vllm.entrypoints.openai.api_server \
  --model /home/models/Qwen3-14B \
  --served-model-name gpt-5.3-codex \
  --port 8001 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.6 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3
```

四个 flag 都是必须的,少一个就静默出问题:

| flag | 不给的后果 |
|---|---|
| `--max-model-len` | Qwen3 系列声明的上下文很长(VL-8B 是 262144),启动检查按声明尺寸算显存,单 die 起不来 |
| `--enable-auto-tool-choice --tool-call-parser hermes` | 模型把工具调用吐成纯文本 `<tool_call>{...}</tool_call>`,codex 不认,**静默什么都不做**——看起来像模型笨,其实是解析没接上 |
| `--reasoning-parser qwen3` | Qwen3 纯文本版默认开思考模式,`<think>` 块混进正文 |

vLLM 0.23.0 注册的 tool parser 名:`hermes` / `qwen3_coder` / `qwen3_xml`。
Qwen3-VL 和 Qwen3 指令版对应 `hermes`;Qwen3-Coder 系列要 `qwen3_coder`。

**卡位别看错**:`npu-smi info` 表里 NPU 列是**卡号**,第二行的 **Phy-ID 才是 die**,
`ASCEND_RT_VISIBLE_DEVICES` 认的是 Phy-ID。显存不够的报错很直白:
`Free memory on device (19.33/61.27 GiB) on startup is less than desired GPU memory utilization`。

## 3. 写 `/root/.codex/config.toml`

```toml
model = "gpt-5.3-codex"
model_provider = "localvllm"
approval_policy = "never"

[model_providers.localvllm]
name = "Local vLLM"
base_url = "http://127.0.0.1:8001/v1"
env_key = "OPENAI_API_KEY"
```

四个容易踩的地方:

- **顶层键必须在任何 `[table]` 之前**。写在后面会被吞进那个 table,变成
  `model_providers.localvllm.approval_policy` 而被静默忽略。
- `approval_policy = "never"` 必须**全局**设。RedRSI 构造命令时不传这个参数,
  光在手工测试时加旗标没用;不设则 `codex exec` 拒绝所有审批请求、一事无成。
- `wire_api` 故意不写,省略即 `responses`。
- `env_key` 指定的环境变量**必须有值**,空值会触发登录流程。

项目级 `.codex/config.toml` 不允许设 `model_provider` / `model_providers`。

## 4. 环境变量(写进 `~/.bashrc`)

```bash
export PATH=/opt/codex:$PATH
export OPENAI_API_KEY=dummy
export CODEX_BIN=codex
export CODEX_MODE=cli
export CODEX_SANDBOX_MODE=workspace-write
```

`CODEX_SANDBOX_MODE` 是 **RedRSI 自己读的**(`codex_api/client.py:592`),codex 本身不认。
不设它的话,RedRSI 在 `write_access=True` 时会无条件加
`--dangerously-bypass-approvals-and-sandbox`。手工测试要显式 `-s workspace-write`。

## 5. 验证

```bash
curl -sf -m 5 http://127.0.0.1:8001/v1/models | head -20

cd /tmp/codex_smoke && git init -q . && echo "x = 1" > a.py
codex exec --skip-git-repo-check -s workspace-write "把 a.py 里的 x 改成 2"
git diff
```

`git diff` 有改动就算通了。没改动且日志里看不到工具调用 → 回去查第 2 步的 parser。

## 6. 已知限制

**`apply_patch` 永久不可用。** codex 首选的改文件工具报 `unsupported call: apply_patch`,
模型只能 fallback 到 `sed` / `cat > file`。根因不是模型名对不上 —— 把
`--served-model-name` 伪装成 `gpt-5.3-codex` 照样报 `Model metadata for gpt-5.3-codex not found`,
说明 **metadata 是从 OpenAI 服务端拉的,不是二进制内置表**,断网环境永远拿不到。
这条路堵死,别再试伪装模型名。

**模型能力边界。** apply_patch 不可用后模型得自己拼 shell 命令,而 shell 里的正则和引号
要塞进 JSON 字符串 —— 14B 两次里错一次(`invalid escape at line 1 column 28`,
vLLM 回 400 `Invalid \escape`)。改一个数字能成,改多行训练逻辑几乎必然失败。
**Qwen3-32B 是起步线**(稠密,加载路径和 8B 同一套)。

`--reasoning-parser qwen3` 只部分生效:第一轮正文确实空了,后续轮次 `<think>` 又漏进正文,不致命。

## 7. 故障对照

| 现象 | 原因 |
|---|---|
| `git diff` 为空、日志无工具调用 | 第 2 步少了 tool parser |
| `codex exec` 拒绝所有操作 | `approval_policy` 没在顶层,被吞进 table |
| 触发登录流程 | `OPENAI_API_KEY` 没值 |
| 解压报错 | 下到的是错误页,`file` 验一下重下 |
| vLLM 起不来、显存不够 | `--max-model-len` 没给,或 die 号看成了卡号 |
| `unsupported call: apply_patch` | 正常,断网环境无解,模型会 fallback |
