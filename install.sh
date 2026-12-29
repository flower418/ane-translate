#!/bin/bash
# 一键安装：编译引擎、下载权重、注册开机自启的本机服务（只监听 127.0.0.1:18099）
set -euo pipefail
cd "$(dirname "$0")"; SRC=$PWD
DEST=${DEST:-$HOME/.ane-translate}; PORT=${PORT:-18099}; LABEL=${LABEL:-ane-translate}
URL=${URL:-https://github.com/flower418/ane-translate/releases/download/weights-v1}
die() { echo "错误：$*" >&2; exit 1; }

[ "$(uname -m)" = arm64 ] || die "只支持 Apple 芯片的 Mac"
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ] || die "需要 macOS 15 或更新"
[ "$(( $(sysctl -n hw.memsize) >> 30 ))" -ge 16 ] || die "需要 16 GB 或更多内存"
xcrun --find clang++ >/dev/null 2>&1 || die "请先运行 xcode-select --install"
command -v brew >/dev/null || die "请先安装 Homebrew：https://brew.sh"
case "$(sysctl -n machdep.cpu.brand_string)" in *M4*) ;; *) echo "提示：只在 M4 上测试过，其他芯片的速度没有数据";; esac

PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null && sleep 1 || true
! lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null || die "端口 $PORT 已被别的程序占用"

mkdir -p "$DEST/ane"
echo "== 编译引擎"
brew list llama.cpp >/dev/null 2>&1 || brew install llama.cpp
engine/build.sh "$DEST/translate-engine"

echo "== 下载权重（5.6 GB，中断后重新运行会接着下）"
cd "$DEST/ane"
while read -r sum f; do
  [ "$(cat ".$f.ok" 2>/dev/null)" = "$sum" ] && continue
  [ "$(df -g . | awk 'NR==2{print $4}')" -ge 3 ] || die "磁盘空间不够"
  echo "$f"
  curl -fL --retry 5 -C - --progress-bar -o "$f.part" "$URL/$f" || [ -s "$f.part" ] || die "$f 下载失败"
  [ "$(shasum -a 256 "$f.part" | cut -d' ' -f1)" = "$sum" ] || { rm -f "$f.part"; die "$f 校验不通过，请重新运行"; }
  case $f in *.tar) tar xf "$f.part"; rm "$f.part";; *) mv "$f.part" "$f";; esac
  echo "$sum" > ".$f.ok"
done < "$SRC/SHA256SUMS"

echo "== 启动服务（第一次要为神经引擎编译，约 1 分钟）"
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>$DEST/translate-engine</string><string>$DEST</string><string>$PORT</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>$DEST/log.txt</string>
</dict></plist>
P
launchctl bootstrap "gui/$(id -u)" "$PLIST"
for _ in $(seq 300); do curl -s --noproxy '*' "127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf --noproxy '*' "127.0.0.1:$PORT/health" >/dev/null || die "服务没有启动，日志在 $DEST/log.txt"
printf '试译：Attention is all you need. → '
curl -s --noproxy '*' "127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nAttention is all you need."}]}' |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
echo "装好了。Chrome 打开 chrome://extensions → 开发者模式 → 加载已解压的扩展程序 → 选 $SRC/extension"
