#!/bin/sh
# Allow ONE user to run ONE exact read-only command as root without a password:
#     dmidecode -t memory
# Nothing else gets root. The rule is checked with `visudo -c` before it is installed.
# Usage:  sudo ./deploy/install-sudoers.sh            (uses the user who called sudo)
#         sudo ./deploy/install-sudoers.sh --remove   (undo)
set -eu

RULE_FILE=/etc/sudoers.d/hw-assistant

if [ "$(id -u)" -ne 0 ]; then
    echo "Please run with sudo." >&2
    exit 1
fi

if [ "${1:-}" = "--remove" ]; then
    rm -f "$RULE_FILE"
    echo "Removed $RULE_FILE"
    exit 0
fi

TARGET_USER="${SUDO_USER:-}"
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
    echo "Run this with sudo from your normal user account." >&2
    exit 1
fi

DMIDECODE=$(command -v dmidecode || true)
if [ -z "$DMIDECODE" ]; then
    echo "dmidecode is not installed. Install it first: sudo apt install dmidecode" >&2
    exit 1
fi

TMP=$(mktemp)
# Arguments are part of the rule, so `sudo dmidecode -t bios` or any other use is still refused.
echo "$TARGET_USER ALL=(root) NOPASSWD: $DMIDECODE -t memory" > "$TMP"
visudo -cf "$TMP" >/dev/null
install -m 0440 -o root -g root "$TMP" "$RULE_FILE"
rm -f "$TMP"
echo "Installed $RULE_FILE:"
cat "$RULE_FILE"
