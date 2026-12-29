const API = 'http://127.0.0.1:18099/v1/chat/completions';

// 只把原文里出现的词条发给模型
const TERMS = {
  'identity shortcut': '恒等捷径连接', 'identity mapping': '恒等映射', 'shortcut connection': '捷径连接',
  'highway network': 'Highway 网络', 'unreferenced': '无参照的', 'ablation': '消融实验', 'ablate': '对…做消融实验',
  'off-by-one': '差一错误', 'speculative decoding': '推测解码', 'fine-tuning': '微调', 'fine-tune': '微调',
  'ground truth': '真实标签', 'embedding': '嵌入', 'attention head': '注意力头', 'rollout': 'rollout',
  'lease': '租约', 'epoch': 'epoch', 'token': 'token', 'agent': '智能体', 'benchmark': '基准测试',
  'ngl': '说实话', 'skill issue': '自己太菜', "we're so back": '我们又支棱起来了', "it's so over": '彻底完了',
  'today years old': '今天才知道', 'hot take': '暴论',
};
const RULES = Object.entries(TERMS).map(([k, v]) => [new RegExp('\\b' + k + '(s|es)?\\b', 'i'), k, v]);

function prompt(text) {
  const hit = RULES.filter(([re]) => re.test(text)).map(([, k, v]) => `${k} 翻译成 ${v}`);
  return (hit.length ? '参考下面的翻译：\n' + hit.join('\n') + '\n' : '') +
    '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n' + text;
}

// 按句切开、凑成 200 字符左右的块，最多 8 块并行翻译
function split(text) {
  const out = [];
  text.split(/\n+/).forEach((line, i) => {
    line.split(/(?<=[.!?]["”)]?)(?<!\b(?:e\.g|i\.e|al|Fig|Eq|Sec|vs|Dr|Mr|Ms)\.)\s+(?=[A-Z“"⟦])/).forEach((s, j) => {
      if (!s.trim()) return;
      const sep = i && !j ? '\n' : '';
      const last = out[out.length - 1];
      if (last && last.text.length + s.length < 200) last.text += (sep || ' ') + s;
      else out.push({ sep, text: s });
    });
  });
  return out;
}

async function stream(text, signal, onText) {
  const r = await fetch(API, {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      messages: [{ role: 'user', content: prompt(text) }], stream: true, max_tokens: 2048,
      temperature: 0.7, top_p: 0.6, top_k: 20, repeat_penalty: 1.05, seed: 1,
    }),
  });
  if (!r.ok) throw new Error(r.status + ' ' + (await r.text()));
  const rd = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = '', out = '';
  for (;;) {
    const { done, value } = await rd.read();
    if (done) return;
    const lines = (buf + value).split('\n');
    buf = lines.pop();
    for (const l of lines) {
      if (!l.startsWith('data: {')) continue;
      const d = JSON.parse(l.slice(6));
      if (d.error) throw new Error(d.error.message);
      const c = d.choices[0] && d.choices[0].delta.content;
      if (c) onText(out += c);
    }
  }
}

chrome.runtime.onConnect.addListener((port) => {
  const ac = new AbortController();
  port.onDisconnect.addListener(() => ac.abort());
  port.onMessage.addListener(async ({ text }) => {
    const parts = split(text).map((p) => ({ ...p, out: '', done: false }));
    // 只显示到第一个没译完的块，读起来是连续的
    const push = () => {
      let s = '';
      for (const p of parts) { s += p.sep + p.out; if (!p.done) break; }
      if (!ac.signal.aborted) port.postMessage({ t: s });
    };
    let next = 0;
    let go;
    const started = new Promise((r) => { go = r; });
    const worker = async (i) => {
      if (i) await started; // 第一块先独占，尽快出字
      while (next < parts.length) {
        const p = parts[next++];
        await stream(p.text, ac.signal, (o) => { p.out = o; go(); push(); });
        p.done = true; go(); push();
      }
    };
    try {
      await Promise.all([0, 1, 2, 3, 4, 5, 6, 7].map(worker));
      port.postMessage({ end: true });
    } catch (e) {
      if (!ac.signal.aborted) port.postMessage({ error: String(e) });
      ac.abort();
    }
  });
});
