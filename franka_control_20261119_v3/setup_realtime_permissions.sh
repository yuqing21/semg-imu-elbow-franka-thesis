#!/usr/bin/env bash
set -euo pipefail
# Configure only liuy's real-time resource limits. Does not run a robot program.
if [[ "$(id -un)" != "liuy" || "$(hostname -s)" != "herbert" ]]; then
  echo 'Run this as liuy on herbert only.' >&2
  exit 1
fi
if ! grep -Eq '^[[:space:]]*session[[:space:]]+required[[:space:]]+pam_limits.so' /etc/pam.d/sshd; then
  echo 'SSH PAM limits are not configured as expected; no changes made.' >&2
  exit 1
fi
destination=/etc/security/limits.d/90-franka-liuy.conf
temporary=$(mktemp)
trap 'rm -f -- "$temporary"' EXIT
cat > "$temporary" <<'LIMITS'
# FR3/libfranka resource limits for liuy only. No robot execution or auto-start.
liuy soft rtprio 99
liuy hard rtprio 99
liuy soft memlock 102400
liuy hard memlock 102400
LIMITS
if [[ -e "$destination" ]] && ! cmp -s "$temporary" "$destination"; then
  echo "Existing $destination differs; refusing to overwrite. Ask for review." >&2
  exit 1
fi
sudo install -o root -g root -m 0644 "$temporary" "$destination"
echo 'Installed liuy real-time limits. New SSH logins should report ulimit -r = 99.'
echo 'This script did not connect to or move the robot. No reboot is needed.'
