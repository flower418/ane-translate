# 测试方法和限制

## 数据从哪来

- **速度**：MacBook Air M4，16 GB。对手是 Homebrew 版 llama.cpp 加官方 Hy-MT3-7B Q4_K_M，整段一次请求。如果让它也切句、4 路并行，论文摘要是 5.9 秒，本项目仍快 2.4 倍。本项目跑 2 次取中位数，llama.cpp 跑 1 次。论文摘要的首字时间是 0.10 秒，llama.cpp 是 1.09 秒。
- **模型大小与得分**：引自 [Hy-MT3 技术报告](https://arxiv.org/abs/2611.27673)，由大模型当裁判打分。89.1 是原版 7B 的成绩，本项目的 4-bit 版没有单独测这一项；在 8 段文字上，它和原版选出同一个词的比例是 97.2%。图里左边的模型都没开思考模式，也没有列全；Qwen3.8-27B 开思考后是 90.6 分。
- **WMT24**：我们自己跑的 997 段全集，用 wmt22-comet-da 打分，其他系统用[赛事公开的译文](https://github.com/wmt-conference/wmt24-news-systems)。一共 22 个系统，本项目排第 3，图里只画了知名的。这些是 2024 年的版本，不代表各家现在的水平；COMET 是自动指标，不等于人工评价。

## 自己跑一遍

```bash
python3 bench/bench.py                       # 本项目
llama-server -m Hy-MT3-7B-Q4_K_M.gguf --jinja -c 4096 -np 4 --kv-unified --port 18090
python3 bench/bench.py --port 18090 --whole  # llama.cpp
```

WMT24 用 `bench/wmt24.py`，重新画图用 `docs/charts.py`，从原始权重转换看 `convert/`。

## 限制

- 只译成中文，只测过英文原文，只在 M4 上测过。
- 翻译时占约 5.3 GB 内存，闲置 10 分钟后自动释放大部分。
- 安装要下载 5.6 GB。国内直连 GitHub 可能下不动，需要代理；中断后重新运行会接着下。
- MacBook Air 没有风扇，长时间连续翻译会变慢。

## 接到别的程序里

引擎监听 `127.0.0.1:18099`，兼容 OpenAI 的 `/v1/chat/completions`，支持流式。提示词和切句方法照 `extension/background.js` 来，速度才和上面一样。

卸载：`./uninstall.sh`
