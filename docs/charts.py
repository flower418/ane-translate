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


# 1. 速度：左边首字，右边全文
D = [('短文章', 0.19, 1.47, 3.33, 15.40), ('论文摘要', 0.10, 1.09, 2.48, 10.62), ('技术博客', 0.09, 0.97, 2.95, 9.21), ('推文', 0.16, 0.34, 1.56, 2.15)]
p = [text(28, 42, '比原版 llama.cpp：出字最多快 11 倍，译完最多快 4.6 倍', 22, weight=700),
     '<rect x="28" y="58" width="12" height="12" rx="3" fill="{us}"/>', text(46, 69, '本项目', 14, 'sub'),
     '<rect x="110" y="58" width="12" height="12" rx="3" fill="{them}"/>', text(128, 69, '原版 llama.cpp', 14, 'sub'),
     text(100, 106, '出第一个字（秒）', 15, weight=600), text(490, 106, '全部译完（秒）', 15, weight=600)]
for i, (n, fa, fb, a, b) in enumerate(D):
    y = 122 + 62 * i
    p.append(text(86, y + 27, n, 15, anchor='end'))
    for x0, k, u, t, f, r in [(100, 210 / 1.47, fa, fb, '.2f', 450), (490, 236 / 15.4, a, b, '.1f', W - 24)]:
        m = t / u
        p += [bar(x0, y, u * k, 18, 'us'), text(x0 + u * k + 8, y + 14, f'{u:{f}}', 14, weight=700),
              bar(x0, y + 20, t * k, 18, 'them'), text(x0 + t * k + 8, y + 34, f'{t + 1e-9:{f}}', 14, 'sub'),
              text(r, y + 28, f'{m:.0f}×' if m >= 10 else f'{m:.1f}×', 25, anchor='end', weight=700)]
save('speed', 122 + 62 * 4 + 8, '本项目与原版 llama.cpp 的首字时间和全文用时对比', p)

# 2. 大小与得分
H, L, R, T, B = 560, 64, 552, 90, 500
X = lambda v: L + 14 + (math.log(v) - math.log(1.6)) / (math.log(85) - math.log(1.6)) * (R - L - 28)
Y = lambda v: B - (v - 76) / (95.5 - 76) * (B - T)
p = [text(28, 42, '7B 的大小，翻译得分高于多个 27B–72B 的模型', 22, weight=700), text(28, 66, '真实场景翻译得分（WildMTBench）', 14, 'sub'),
     f'<rect x="{L}" y="{T - 6}" width="{X(16) - L:.1f}" height="{B - T + 6}" rx="8" fill="{{zone}}"/>', text(L + 12, T + 34, '16 GB 的 Mac 装得下', 13, 'sub', weight=600)]
for v in (80, 85, 90, 95):
    p += [f'<line x1="{L}" x2="{W - 24}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{{line}}"/>', text(L - 10, Y(v) + 5, v, 13, 'sub', 'end')]
for v in (2, 4, 7, 15, 30, 70):
    p.append(text(X(v), B + 22, f'{v}B', 13, 'sub', 'middle'))
p += [text((L + R) / 2, B + 45, '参数量', 13, 'sub', 'middle'), text((R + W - 24) / 2, B + 22, '云端大模型', 13, 'sub', 'middle'),
      f'<line x1="{R + 8}" x2="{R + 8}" y1="{T - 6}" y2="{B}" stroke="{{line}}"/>']
for n, x, s, dx, dy, an in [('Tower-Plus-72B', X(72), 84.55, 31, 25, 'end'), ('Index-Translate-35B', X(35), 86.47, 0, -14, 'middle'), ('Qwen3.8-27B', X(27), 85.46, -12, -4, 'end'),
                            ('Gemma4-31B', X(31), 84.77, 8, 25, 'end'), ('Hy-MT3-30B', X(30), 91.30, 0, -14, 'middle'), ('Index-Translate-9B', X(9), 85.94, -12, 5, 'end'),
                            ('Hy-MT3-1.8B', X(1.8), 84.45, 12, 9, 'start'), ('Gemma4-E4B', X(4), 82.11, 12, 5, 'start'), ('Index-Translate-2B', X(2), 77.56, 12, 5, 'start'),
                            ('DeepSeek-V4.1-Flash', 592, 94.21, 13, 5, 'start'), ('GPT-6.1-Sol', 592, 92.50, 13, 5, 'start'), ('Claude Opus 5.5', 734, 92.09, 13, 5, 'start'), ('Gemini 4 Argon', 660, 90.30, 0, -14, 'middle')]:
    p += [dot(x, Y(s), 7, 'them'), text(x + dx, Y(s) + dy, n, 13, 'sub', an)]
p += [dot(X(7), Y(89.09), 12, 'us'), text(X(7) - 20, Y(89.09) + 6, '本项目  89.1', 16, anchor='end', weight=700)]
save('size', H, '模型大小与翻译得分：7B 得 89.1，高于多个 27B 到 72B 的模型', p)

# 3. WMT24
D = [('Tower-70B', 86.76), ('某商业翻译引擎', 85.81), ('本项目', 85.37), ('Claude 3.5', 84.88), ('GPT-4', 84.84), ('Gemini 1.5 Pro', 84.06), ('Llama 3 70B', 82.40)]
x0, x1 = 160, W - 90
X = lambda v: x0 + (v - 82) / (87 - 82) * (x1 - x0)
p = [text(28, 42, 'WMT24 英译中得分超过 GPT-4 和 Claude 3.5', 22, weight=700), text(28, 66, 'COMET，越高越好', 14, 'sub')]
yb = 96 + 36 * len(D)
for v in range(82, 88):
    p += [f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="88" y2="{yb - 8}" stroke="{{line}}"/>', text(X(v), yb + 12, v, 13, 'sub', 'middle')]
for i, (n, s) in enumerate(D):
    y, us = 108 + 36 * i, n == '本项目'
    p += [text(x0 - 16, y + 5, n, 15, 'ink' if us else 'sub', 'end', 700 if us else 400), dot(X(s), y, 11 if us else 8, 'us' if us else 'them'),
          text(X(s) + 18, y + 5, f'{s:.1f}', 15 if us else 14, 'ink' if us else 'sub', weight=700 if us else 400)]
save('wmt24', yb + 28, 'WMT24 英译中 COMET 得分：本项目 85.4，GPT-4 84.8，Claude 3.5 84.9', p)
