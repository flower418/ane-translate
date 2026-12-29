# 从原始权重重新转换

平时不需要：`install.sh` 会直接下载转换好的文件。想改量化方式、列数或缓存长度时再用。

需要约 40 GB 磁盘空间。发布的权重就是用这些脚本转换的；整理进仓库时改过文件路径，**没有再从头完整跑过一遍**，遇到问题请提 issue。

```bash
mkdir work && cd work
uv venv -p 3.12 && uv pip install coremltools numpy tokenizers mlx gguf
export PYTHONPATH=..

# 1. 原始权重（15 GB）放进 work/hf
#    https://modelscope.cn/models/Tencent-Hunyuan/Hy-MT3-7B 或 https://huggingface.co/tencent/Hy-MT3-7B

# 2. 校准数据：拿几篇英文文章，需要本机翻译服务在运行
.venv/bin/python ../calib.py a.txt b.txt c.txt

# 3. 原模型逐层跑一遍，记下标准答案和激活统计
.venv/bin/python ../fwd.py ref

# 4. 4-bit 量化（每 8 行共用一张 16 级查找表，再加每行一个缩放），同时和原模型比 KL
.venv/bin/python ../fwd.py q 8 w

# 5. 转成 Core ML：每 4 层一个，外加输出头。32 列、1024 格缓存
for i in 0 1 2 3 4 5 6 7 head; do .venv/bin/python ../conv.py $i 32 1024; done   # 产物在 m/，词向量在 embed.f16

# 6. 草稿模型和词表
llama-quantize --allow-requantize Hy-MT3-1.8B-Q4_K_M.gguf draft.gguf Q4_0
.venv/bin/python ../vocab.py Hy-MT3-7B-Q4_K_M.gguf vocab.gguf
```
