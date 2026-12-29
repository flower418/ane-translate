# ane-translate

在 MacBook Air 上本地运行的翻译工具。

使用腾讯的 7B 翻译模型 Hy-MT3。我们为 M4 芯片重写了推理引擎，使其得到大幅提速。

<img src="docs/demo.gif" width="640" alt="在 arXiv 页面上按一下 Control，译文出现在摘要下面">

## 速度

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg"><img src="docs/speed-light.svg" alt="首字延时和全文用时"></picture>

## 翻译质量

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/size-dark.svg"><img src="docs/size-light.svg" alt="模型大小与翻译得分：7B 得 89.1，高于多个 27B 到 72B 的模型"></picture>

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/wmt24-dark.svg"><img src="docs/wmt24-light.svg" alt="WMT24 英译中：本项目 85.4，Claude 3.5 84.9，GPT-4 84.8"></picture>

## 安装

需要 M4、16 GB 内存、macOS 15 和 [Homebrew](https://brew.sh)。

```bash
git clone https://github.com/flower418/ane-translate && cd ane-translate && ./install.sh
```

然后打开 `chrome://extensions`，开启开发者模式，点“加载已解压的扩展程序”，选择 `extension` 文件夹。

## 使用

把鼠标放在一段英文上，按一下 Control 显示译文，再按一次收起。如果选中了文字，就只翻译选中的部分。

## 原理

大模型每生成一个词，都要把全部权重从内存读一遍，时间主要花在这里。

我们用一个 1.8B 的小模型在 GPU 上预测接下来的几个词，再由 7B 在神经引擎上一次验证。预测对了，读一遍权重就能得到好几个词；预测错了，以 7B 的结果为准。

---

测试方法和限制见 [docs/details.md](docs/details.md)。模型来自腾讯 [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3)，GPU 部分用了 [llama.cpp](https://github.com/ggml-org/llama.cpp)。Apache 2.0。
