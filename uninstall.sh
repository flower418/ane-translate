#!/bin/bash
# 停掉服务，删除引擎和权重
LABEL=${LABEL:-ane-translate}; DEST=${DEST:-$HOME/.ane-translate}
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
[ -x "$DEST/translate-engine" ] && rm -rf "$DEST"
echo "已卸载。插件请在 chrome://extensions 里移除。"
