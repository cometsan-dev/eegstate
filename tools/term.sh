#!/bin/zsh
# macOS の Terminal.app の新しいウィンドウでコマンドを実行し、出力を logs/<name>.log に残す。
#
# Bluetooth (CoreBluetooth) は「責任プロセス」のアプリに権限が要る。Claude Code のシェルから
# 直接 muselsl を動かすと Info.plist に Bluetooth の宣言が無いため macOS に強制終了される。
# Terminal.app 経由なら Terminal に権限が付き、HANDOFF の想定どおり動く。
#
#   tools/term.sh <name> <command...>
#   例: tools/term.sh muselsl_list muselsl list
#       tools/term.sh muselsl muselsl stream
# PID は logs/<name>.pid (exec するのでコマンド本体の PID)。止めるときは kill -INT <pid> か、そのウィンドウで Ctrl+C。
set -eu
ROOT="${0:A:h:h}"
NAME="$1"; shift
LOG="$ROOT/logs/$NAME.log"
PIDF="$ROOT/logs/$NAME.pid"
CMDF="$ROOT/logs/.run_$NAME.command"
mkdir -p "$ROOT/logs"
: > "$LOG"
rm -f "$PIDF"
{
  echo '#!/bin/zsh'
  echo "cd ${(q)ROOT}"
  echo 'source .venv/bin/activate'
  echo 'export PYTHONUNBUFFERED=1'
  echo "LOG=${(q)LOG}"
  echo 'exec > >(tee -a "$LOG") 2>&1'
  echo 'echo "[start $(date "+%Y-%m-%d %H:%M:%S")] '"${(q)*}"'"'
  echo "echo \$\$ > ${(q)PIDF}"
  echo "exec ${(q)@}"
} > "$CMDF"
chmod +x "$CMDF"
open -a Terminal "$CMDF"
echo "Terminal で起動: $* (ログ: $LOG)"
