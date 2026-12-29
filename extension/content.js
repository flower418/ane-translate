// 单按一下 Control：有选中文字就只翻译选中的部分（浮窗显示），否则翻译鼠标所指的段落；再按一次收起
(() => {
  if (window.__anet) return;
  window.__anet = true;

  const style = document.createElement('style');
  style.textContent =
    '.anet-tr{display:block;margin-top:.25em;opacity:.85;white-space:pre-line}.anet-err{color:#c00!important}' +
    '.anet-pop{position:fixed;z-index:2147483647;max-width:360px;padding:6px 10px;border-radius:6px;' +
    'background:#fff;color:#222;font:14px/1.5 system-ui,sans-serif;white-space:pre-line;max-height:60vh;overflow:auto;box-shadow:0 2px 12px rgba(0,0,0,.25)}';
  (document.head || document.documentElement).appendChild(style);

  let mx = -1, my = -1, armed = false, pop = null;
  addEventListener('mousemove', (e) => { mx = e.clientX; my = e.clientY; }, true);

  const isBlock = (el) => {
    const d = getComputedStyle(el).display;
    return d !== 'contents' && !d.startsWith('inline');
  };

  function paragraphAt(x, y) {
    let el = document.elementFromPoint(x, y);
    if (!el) return null;
    const tr = el.closest('.anet-tr');
    if (tr) return tr.parentElement;
    while (el && el !== document.body && !isBlock(el)) el = el.parentElement;
    return el && el !== document.body && el !== document.documentElement ? el : null;
  }

  const MATH = 'math,mjx-container,.MathJax,.katex,.ltx_Math';

  // 取段落文字，公式换成 ⟦n⟧，译完再放回原公式
  function extract(el) {
    const math = [];
    let text = '';
    const walk = (n) => {
      if (n.nodeType === 3) { text += n.data.replace(/\s+/g, ' '); return; }
      if (n.nodeType !== 1 || n.matches('.anet-tr,script,style,noscript')) return;
      if (n.matches(MATH)) { text += '⟦' + math.push(n) + '⟧'; return; }
      if (n.tagName === 'BR') { text += '\n'; return; }
      if (getComputedStyle(n).display === 'none') return;
      const block = n !== el && isBlock(n);
      if (block) text += '\n';
      n.childNodes.forEach(walk);
      if (block) text += '\n';
    };
    walk(el);
    return { text: text.replace(/ *\n\s*/g, '\n').trim(), math };
  }

  function render(node, text, math) {
    node.replaceChildren(...text.split(/(⟦\d+⟧)/).map((p) => {
      const m = /^⟦(\d+)⟧$/.exec(p);
      return m && math[m[1] - 1] ? math[m[1] - 1].cloneNode(true) : p;
    }));
  }

  function request(text, node, math = []) {
    const port = chrome.runtime.connect();
    node.anetPort = port;
    port.onMessage.addListener((m) => {
      if (m.t) render(node, m.t, math);
      if (m.error) {
        node.classList.add('anet-err');
        node.textContent = '[翻译失败] ' + m.error;
      }
      if (m.end || m.error) port.disconnect();
    });
    port.postMessage({ text });
  }

  function drop(node) {
    node.anetPort.disconnect();
    node.remove();
  }

  function closePop() {
    if (pop) drop(pop);
    pop = null;
  }

  function translateSelection(sel) {
    const r = sel.getRangeAt(0).getBoundingClientRect();
    pop = document.createElement('div');
    pop.className = 'anet-pop';
    pop.textContent = '…';
    pop.style.left = Math.max(4, Math.min(r.left, innerWidth - 370)) + 'px';
    pop.style.top = (r.bottom + 6 + 80 > innerHeight ? Math.max(4, r.top - 86) : r.bottom + 6) + 'px';
    document.documentElement.appendChild(pop);
    request(sel.toString().trim(), pop);
  }

  function translateAt() {
    if (pop) return closePop();
    const sel = getSelection();
    if (sel && !sel.isCollapsed && sel.toString().trim()) return translateSelection(sel);
    const el = paragraphAt(mx, my);
    if (!el) return;
    const old = el.querySelector(':scope > .anet-tr');
    if (old) return drop(old);
    const { text, math } = extract(el);
    if (!text) return;
    const s = document.createElement('font');
    s.className = 'anet-tr';
    s.textContent = '…';
    el.appendChild(s);
    request(text, s, math);
  }

  // 单按：Control 按下到松开之间没有别的键、没有点鼠标
  addEventListener('keydown', (e) => {
    if (e.key !== 'Control') armed = false;
    else if (!e.repeat) armed = true;
  }, true);
  addEventListener('mousedown', (e) => {
    armed = false;
    if (pop && !pop.contains(e.target)) closePop();
  }, true);
  addEventListener('blur', () => { armed = false; });
  addEventListener('keyup', (e) => {
    if (e.key === 'Control' && armed) translateAt();
    armed = false;
  }, true);
})();
