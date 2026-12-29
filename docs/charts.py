#!/usr/bin/env python3
"""生成 README 里的图（浅色、深色各一份）。数据来源写在每张图下面。"""
import math
from pathlib import Path

THEMES = {
    'light': dict(bg='#ffffff', ink='#191919', sub='#666666', line='#e4e4e4', us='#257de0', them='#b9bec6', zone='#eef5fd'),
    'dark': dict(bg='#0d1117', ink='#efefef', sub='#9c9c9c', line='#2b3138', us='#338ced', them='#5b636e', zone='#122135'),
}
W = 880


def text(x, y, s, size=14, fill='ink', anchor='start', weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{{{fill}}}">{s}</text>'


def bar(x, y, w, h, c):
    return f'<path d="M{x} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v{h - 8}a4 4 0 0 1 -4 4h-{w - 4:.1f}z" fill="{{{c}}}"/>'


def dot(x, y, r, c):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{{{c}}}" stroke="{{bg}}" stroke-width="2"/>'


def save(name, h, label, parts):
    for t, c in THEMES.items():
        body = '\n'.join(parts)
        for k, v in c.items():
            body = body.replace('{' + k + '}', v)
        (Path(__file__).parent / f'{name}-{t}.svg').write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" role="img" aria-label="{label}" '
            f'font-family="-apple-system,BlinkMacSystemFont,PingFang SC,Microsoft YaHei,Noto Sans CJK SC,Segoe UI,sans-serif">\n'
            f'<rect width="{W}" height="{h}" rx="12" fill="{c["bg"]}"/>\n{body}\n</svg>\n', encoding='utf-8')


# 1. 速度
p = [text(28, 42, '同一台 MacBook Air，快到 4.6 倍', 22, weight=700), text(28, 66, '翻译用时，秒', 14, 'sub'),
     '<rect x="640" y="52" width="12" height="12" rx="3" fill="{us}"/>', text(658, 63, '本项目', 14, 'sub'),
     '<rect x="722" y="52" width="12" height="12" rx="3" fill="{them}"/>', text(740, 63, '原版 llama.cpp', 14, 'sub')]
y, x0, k = 96, 130, 560 / 15.4
for n, a, b, m in [('短文章', 3.33, 15.40, '4.6×'), ('论文摘要', 2.48, 10.62, '4.3×'), ('技术博客', 2.95, 9.21, '3.1×'), ('推文', 1.56, 2.15, '1.4×')]:
    p += [text(x0 - 14, y + 28, n, 15, anchor='end'), bar(x0, y, a * k, 20, 'us'), text(x0 + a * k + 8, y + 15, f'{a:.1f}', 14, weight=700),
          bar(x0, y + 22, b * k, 20, 'them'), text(x0 + b * k + 8, y + 37, f'{b + 1e-9:.1f}', 14, 'sub'), text(W - 28, y + 31, m, 28, 'ink', 'end', 700)]
    y += 62
save('speed', y + 6, '翻译用时对比：本项目比原版 llama.cpp 快 1.4 到 4.6 倍', p)

# 2. 大小与得分
H, L, R, T, B = 500, 64, 640, 100, 440
X = lambda v: L + 14 + (math.log(v) - math.log(1.6)) / (math.log(85) - math.log(1.6)) * (R - L - 28)
Y = lambda v: B - (v - 76) / (95 - 76) * (B - T)
p = [text(28, 42, '只有 7B，得分却超过好几个 27B–72B 的大模型', 22, weight=700), text(28, 66, '真实场景翻译得分（WildMTBench，满分 100）与模型大小', 14, 'sub'),
     f'<rect x="{L}" y="{T - 14}" width="{X(16) - L:.1f}" height="{B - T + 14}" rx="8" fill="{{zone}}"/>', text(L + 12, T + 24, '16 GB 的 Mac 装得下', 13, 'sub', weight=600)]
for v in (80, 85, 90, 95):
    p += [f'<line x1="{L}" x2="{R + 6}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{{line}}"/>', text(L - 10, Y(v) + 5, v, 13, 'sub', 'end')]
for v in (2, 4, 7, 15, 30, 70):
    p.append(text(X(v), B + 22, f'{v}B', 13, 'sub', 'middle'))
p += [text((L + R) / 2, B + 44, '参数量', 13, 'sub', 'middle'), text(730, B + 22, '云端大模型', 13, 'sub', 'middle'), text(730, B + 40, '（思考模式）', 12, 'sub', 'middle'),
      f'<line x1="{R + 6}" x2="{R + 6}" y1="{T - 14}" y2="{B}" stroke="{{line}}"/>']
for n, v, s, dx, dy, an in [('Tower-Plus-72B', 72, 84.55, 34, 24, 'end'), ('Index-Translate-35B', 35, 86.47, 12, 0, 'start'), ('Qwen3.8-27B', 27, 85.46, -12, 5, 'end'),
                            ('Gemma4-31B', 31, 84.77, 0, 24, 'middle'), ('Hy-MT3-30B', 30, 91.30, 12, 5, 'start'), ('Index-Translate-9B', 9, 85.94, -12, 5, 'end'),
                            ('Hy-MT3-1.8B', 1.8, 84.45, 12, 5, 'start'), ('Gemma4-E4B', 4, 82.11, 12, 5, 'start'), ('Index-Translate-2B', 2, 77.56, 12, -1, 'start'), ('Gemma4-E2B', 2, 76.90, 12, 11, 'start')]:
    p += [dot(X(v), Y(s), 7, 'them'), text(X(v) + dx, Y(s) + dy, n, 13, 'sub', an)]
for n, s in [('DeepSeek-V4.1-Flash', 94.21), ('GPT-6.1-Sol', 92.50), ('Claude Opus 5.5', 92.09), ('Gemini 4 Argon', 90.30)]:
    p += [dot(R + 34, Y(s), 7, 'them'), text(R + 48, Y(s) + (0 if n.startswith('GPT') else 13 if n.startswith('Claude') else 5), f'{n}  {s:.1f}', 13, 'sub')]
p += [dot(X(7), Y(89.09), 12, 'us'), text(X(7), Y(89.09) - 38, '本项目用的 7B', 16, anchor='middle', weight=700), text(X(7), Y(89.09) - 19, '89.1', 16, anchor='middle', weight=700),
      text(28, H - 8, '', 12, 'sub')]
save('size', H, '模型大小与翻译得分：7B 得 89.1，高于 27B 到 72B 的多个开源模型', p)

# 3. WMT24
D = [('Tower-70B', 86.76), ('某商业翻译引擎', 85.81), ('本项目', 85.37), ('Claude 3.5', 84.88), ('GPT-4', 84.84), ('Gemini 1.5 Pro', 84.06), ('Llama 3 70B', 82.40)]
x0, x1 = 160, W - 90
X = lambda v: x0 + (v - 82) / (87 - 82) * (x1 - x0)
p = [text(28, 42, 'WMT24 英译中：一台笔记本，超过 GPT-4 和 Claude 3.5', 22, weight=700), text(28, 66, 'COMET 得分，997 段全集，各系统用的是 2024 年参赛时的译文', 14, 'sub')]
yb = 96 + 36 * len(D)
for v in range(82, 88):
    p += [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="88" y2="{yb - 8}" stroke="{{line}}"/>', text(X(v), yb + 12, v, 13, 'sub', 'middle')]
for i, (n, s) in enumerate(D):
    y, us = 108 + 36 * i, n == '本项目'
    p += [text(x0 - 16, y + 5, n, 15, 'ink' if us else 'sub', 'end', 700 if us else 400), dot(X(s), y, 11 if us else 8, 'us' if us else 'them'),
          text(X(s) + 18, y + 5, f'{s:.1f}', 15 if us else 14, 'ink' if us else 'sub', weight=700 if us else 400)]
save('wmt24', yb + 28, 'WMT24 英译中 COMET 得分：本项目 85.4，GPT-4 84.8，Claude 3.5 84.9', p)
