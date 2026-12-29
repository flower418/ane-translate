# ane-translate

**在 MacBook Air 上跑 7B 翻译大模型，鼠标指着英文按一下 Control，0.1 秒开始出中文。**

装好后不联网，不花钱，不用 API 密钥。

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg"><img src="docs/speed-light.svg" alt="翻译用时：本项目比原版 llama.cpp 快 1.4 到 4.6 倍"></picture>

## 小，但是能打

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/size-dark.svg"><img src="docs/size-light.svg" alt="模型大小与翻译得分：7B 得 89.1，高于多个 27B 到 72B 的模型"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/wmt24-dark.svg"><img src="docs/wmt24-light.svg" alt="WMT24 英译中：本项目 85.4，Claude 3.5 84.9，GPT-4 84.8"></picture>

## 装上就用

需要 M4、16 GB 内存、macOS 15 和 [Homebrew](https://brew.sh)。

```bash
git clone https://github.com/flower418/ane-translate && cd ane-translate && ./install.sh
```

再打开 `chrome://extensions`，开启开发者模式，点“加载已解压的扩展程序”，选 `extension` 文件夹。

- **译一段**：鼠标放在段落上，按一下 Control
- **译几个词**：选中文字，按一下 Control
- **收起**：再按一次

## 为什么这么快

大模型每写一个词，都要把几 GB 的权重从内存里读一遍。慢就慢在这里，芯片其实一直在等。

所以我们让一个 1.8B 的小模型在 GPU 上先猜后面几个词，7B 在神经引擎上一次检查完。猜对了，读一遍就能写出好几个词；猜错了，以 7B 为准。

---

测试方法、数据来源和已知限制见 [docs/details.md](docs/details.md)。模型来自腾讯 [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3)，GPU 部分用了 [llama.cpp](https://github.com/ggml-org/llama.cpp)。Apache 2.0。
