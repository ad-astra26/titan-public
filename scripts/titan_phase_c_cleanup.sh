#!/bin/bash
# Clears what a stopped Titan left behind. The service runs it before every start and after every stop.
#
#   TITAN_ID    — his id. Default: the same as titan_hcl.core.state_registry.resolve_titan_id falls back to.
#   TITAN_ROOT  — the folder he is installed in. Default: the one this script lies in.
#
#   1. Python processes whose parent died without them.
#   2. data/titan_hcl.pid, which would stop the next start.
#   3. The sockets of the last kernel.
#   4. /dev/shm/titan_<ID>/: the kernel builds it again from its snapshot; a half-written slot must not live on.
#
# Only processes that run inside TITAN_ROOT are touched, so another Titan on the same machine is safe.
set -u

TITAN_ID="${TITAN_ID:-T1}"
# Default root = two levels up from this script (…/scripts/ -> repo root).
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TITAN_ROOT="${TITAN_ROOT:-$(cd "${_SELF_DIR}/.." && pwd)}"

# Canonical process identity. Never hand-roll a `pkill -f` argv pattern here —
# setproctitle makes those silently match nothing.
# shellcheck source=lib/titan_identity.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/titan_identity.sh"


TITAN_DATA="${TITAN_ROOT}/data"
TITAN_BIN_DIR="${TITAN_ROOT}/bin"
TITAN_SHM="/dev/shm/titan_${TITAN_ID}"
TITAN_BUS_SOCK="/tmp/titan_bus_${TITAN_ID}.sock"
TITAN_KERNEL_RPC_SOCK="/tmp/titan_kernel_${TITAN_ID}.sock"
TITAN_PID_FILE="${TITAN_DATA}/titan_hcl.pid"

log() { echo "[titan-cleanup ${TITAN_ID}] $*"; }

# ── 1. Kill this install's Python multiprocessing orphans + legacy main ──
log "killing Python orphans (cwd=${TITAN_ROOT})"
# Kill by CWD, not argv. It is also what the log line above always claimed.
_orphans="$(titan_pids_under_root "${TITAN_ROOT}")"
if [ -n "${_orphans}" ]; then
    log "  $(printf '%s\n' "${_orphans}" | wc -l) Titan process(es) under "${TITAN_ROOT}" — SIGKILL"
    # shellcheck disable=SC2086
    kill -9 ${_orphans} 2>/dev/null || true
else
    log "  none found"
fi

# ── 2. Kill any Rust daemon processes that escaped pdeathsig ──
log "killing Rust daemon orphans (binary=${TITAN_BIN_DIR}/*)"
pkill -9 -f "${TITAN_BIN_DIR}/titan-" 2>/dev/null || true
for sym in /usr/local/bin/titan-*; do
    [ -L "$sym" ] || continue
    target="$(readlink "$sym" 2>/dev/null || true)"
    case "$target" in
        "${TITAN_BIN_DIR}/"*)
            pkill -9 -f "$sym" 2>/dev/null || true
            ;;
    esac
done

# ── 3. Remove stale lock / pid / socket files ──
log "removing stale pid + sockets"
rm -f "${TITAN_PID_FILE}" 2>/dev/null || true
rm -f "${TITAN_BUS_SOCK}" 2>/dev/null || true
rm -f "${TITAN_KERNEL_RPC_SOCK}" 2>/dev/null || true

# ── 4. Wipe /dev/shm/titan_<ID> slot files ──
# Kernel-rs recreates from L0 snapshot at next boot; stale half-written slot
# bytes from a panic'd kernel must NOT persist. Durable state lives in
# data/snapshots/, NOT /dev/shm.
if [ -d "${TITAN_SHM}" ]; then
    log "wiping ${TITAN_SHM}/* (kernel will rebuild from L0 snapshot)"
    rm -rf "${TITAN_SHM}"/* 2>/dev/null || true
fi

# ── 5. Brief grace period ──
sleep 1

log "cleanup done"
exit 0
