# ane-translate

**在 16 GB 的 M4 MacBook Air 上，本地跑 7B 翻译大模型：0.1 秒出字，3 秒译完一段论文。**

比原版 llama.cpp 最多快 4.6 倍，WMT24 英译中得分超过参赛的 GPT-4 和 Claude 3.5。全程离线，不要 API 密钥。

*A local English→Chinese translator for Apple Silicon. It runs Hy-MT3-7B on the Neural Engine and drafts with a 1.8B model on the GPU: up to 4.6x faster than stock llama.cpp on a fanless 16 GB M4 MacBook Air.*

![速度对比](docs/speed.svg)

## 安装

```bash
git clone https://github.com/flower418/ane-translate && cd ane-translate && ./install.sh
```

需要 M4、16 GB 内存、macOS 15 以上、[Homebrew](https://brew.sh) 和 Xcode 命令行工具。会下载 5.6 GB 权重，装完占约 6 GB。只在 M4 上测试过。国内直连 GitHub 可能下不动，需要代理；中断后重新运行会接着下。

然后装插件：Chrome 打开 `chrome://extensions` → 开发者模式 → 加载已解压的扩展程序 → 选 `extension/` 文件夹。

**用法：把鼠标放在一段英文上，单按一下 Control。** 有选中文字就只译选中的部分，再按一次收起。公式会原样保留。

## 有多快

| | llama.cpp | 本项目 | |
|---|---|---|---|
| 论文摘要（ResNet） | 10.6 秒 | **2.5 秒** | 4.3 倍 |
| 技术博客一段 | 9.2 秒 | **3.0 秒** | 3.1 倍 |
| 短文章（5 段） | 15.4 秒 | **3.3 秒** | 4.6 倍 |
| 推文 | 2.2 秒 | **1.6 秒** | 1.4 倍 |
| 首字（论文摘要） | 1.09 秒 | **0.10 秒** | 11 倍 |

llama.cpp 是 Homebrew 版加官方 Hy-MT3-7B Q4_K_M，整段一次请求，也就是最常见的用法。如果让它也切块、4 路并行，论文摘要是 5.9 秒，本项目仍快 2.4 倍。

## 译得多好

**WMT24 英译中全集 997 段**，用赛事公开的各系统译文，和本项目的译文过同一个 COMET（wmt22-comet-da）：

| 系统 | COMET |
|---|---|
| Unbabel Tower-70B | 86.76 |
| ONLINE-B（匿名商业翻译引擎） | 85.81 |
| **本项目，MacBook Air 本地运行** | **85.37** |
| Claude 3.5 | 84.88 |
| GPT-4 | 84.84 |
| Gemini 1.5 Pro | 84.06 |
| Llama 3 70B | 82.40 |

连同本项目共 22 个系统，排第 3（21 个公开系统全部参与打分，表里只列了知名的）。这些是 2024 年参赛时的版本，不代表各家现在的模型；COMET 是自动指标，不等于人工评价。

**和 2026 年的模型比**，直接引用 [Hy-MT3 技术报告](https://arxiv.org/abs/2611.27673)的真实场景测试 WildMTBench（非思考模式，满分 100）：

| 模型 | 得分 | 能装进 16 GB 吗 |
|---|---|---|
| Qwen3.8-Max | 90.94 | 否 |
| DeepSeek-V4.1-Flash | 89.82 | 否 |
| **Hy-MT3-7B（本项目用的模型）** | **89.09** | **能** |
| Index-Translate-35B-A3B | 86.47 | 否 |
| Index-Translate-9B | 85.94 | 能 |
| Qwen3.8-27B | 85.46 | 否 |
| Gemma4-31B | 84.77 | 否 |
| Tower-Plus-72B | 84.55 | 否 |
| Gemma4-E4B | 82.11 | 能 |

**表里能装进 16 GB 的模型中，它得分最高。** 89.09 是报告里原版 7B 的成绩，本项目的 4-bit 版没有单独测这一项。我们测过量化损失：8 段文字上，和原版选出同一个词的比例是 97.2%。

## 为什么快

大模型每出一个词，都要把几 GB 权重从内存读一遍。瓶颈是内存，算力大多闲着。

1. **7B 放在神经引擎上。** 这块 M4 的神经引擎实测约 14 TFLOPS，GPU 约 2.7。它一步算 32 个词，和算 1 个词几乎一样快，约 80 毫秒。
2. **1.8B 在 GPU 上先猜。** 7B 一步验证多个词，猜对就省下好几次读内存。**每个词都由 7B 决定**，1.8B 只影响速度。
3. **两边同时跑，互不等待。** 两个模型词表不同，草稿按文字对齐。
4. **长文按句切块，合并进同一步**，把空着的计算位填满。

7B 用自己做的 4-bit 量化：每 8 行权重共用一张 16 级的非均匀查找表，再给每行一个缩放。

## 限制

- 只译成中文，目前只测过英文原文。
- 翻译时占约 5.3 GB 内存；闲置 10 分钟后，神经引擎那 3.7 GB 会自动释放，再用时不到 1 秒恢复。
- MacBook Air 没有风扇，长时间连续翻译会降速。

## 复现

```bash
python3 bench/bench.py                       # 本项目
llama-server -m Hy-MT3-7B-Q4_K_M.gguf --jinja -c 4096 -np 4 --kv-unified --port 18090
python3 bench/bench.py --port 18090 --whole  # llama.cpp
```

上面本项目的速度是跑 2 次取中位数，llama.cpp 跑 1 次。WMT24 见 `bench/wmt24.py`，权重转换见 `convert/`。

接口兼容 OpenAI 的 `/v1/chat/completions`（支持流式），只监听 `127.0.0.1:18099`。提示词要和 `extension/background.js` 里的一致。

卸载：`./uninstall.sh`

## 致谢

模型来自腾讯混元 [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3)，GPU 推理用 [llama.cpp](https://github.com/ggml-org/llama.cpp)。本项目与腾讯无关。代码和权重都是 Apache 2.0，见 `NOTICE`。
