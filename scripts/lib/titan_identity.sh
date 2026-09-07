#!/bin/bash
# Canonical "is this Titan process alive?" predicates. Source, don't reinvent.
#
# WHY THIS FILE EXISTS
# --------------------
# Every Titan process rewrites its own identity at startup.
#
# That rewrite REPLACES the original argv. So a `pgrep -f` pattern written
# against the launch command line — the interpreter path, the venv path, a CLI
# flag like `--server`. The flag still exists (`scripts/titan_hcl.py:769`); it
# just is not on the live cmdline any more.
#
# That is exactly how `observatory_watchdog.sh` came to send
#   "Backend (7777): HTTP 000 (process: no) — likely crashed"
# for a T1 whose API was answering /health in 9 ms. The predicate `pgrep -f
# "titan_hcl.*--server"` had become a constant `no`, which ALSO made the
# accurate "event loop overloaded" branch dead code and disabled the script's
# own boot grace period. One stale pattern, three broken behaviours.
#
# THE RULE: match on `comm` with `pgrep -x`, never on argv with `pgrep -f`.
#   * `-x` compares the process NAME, so it cannot self-match the shell running
#     the check — a `pgrep -f` for a pattern that appears in your own command
#     line always finds itself, which has produced two false readings in this
#     codebase already.
# `comm` is capped at 15 bytes by the kernel; every name below is within it.

titan_hcl_running()      { pgrep -x titan_hcl      >/dev/null 2>&1; }
titan_api_running()      { pgrep -x titan_hcl_api  >/dev/null 2>&1; }
titan_kernel_running()   { pgrep -x titan-kernel-rs >/dev/null 2>&1; }

# The process that actually serves port 7777. Used to tell "crashed" from
# "alive but not answering", which is the distinction the alert text depends on.
titan_backend_running()  { titan_api_running; }

titan_backend_pid()      { pgrep -x titan_hcl_api | head -1; }

# ── Instance-scoped process enumeration (feeds the phase-C cleanup kills) ─────
#
# Print the pids of Titan processes whose CWD is under $1.
#
# WHY CWD. The cleanup scripts used to match argv (`pkill -9 -f
# "/projects/titan/.*python.*titan_hcl"`).
#
# `comm` alone is NOT a substitute: T2 and T3 share a host, so a bare
# `pkill -x titan_hcl` there kills the other Titan. cwd both survives
# setproctitle AND preserves per-instance scoping — and it is what the scripts'
# own log line always claimed to use ("killing T1 Python orphans
# (cwd=/projects/titan/)"). argv was only ever a proxy for cwd that stopped
# being true.
#
# Listing is deliberately SEPARATE from killing: the caller decides, and this
# stays testable without a test ever sending a signal.
titan_pids_under_root() {
    local root="${1:-}"
    if [ -z "$root" ]; then
        echo "titan_pids_under_root: a project root is required — an unscoped" \
             "kill list would take out every Titan on the host" >&2
        return 2
    fi
    root="${root%/}"

    local d pid cwd comm
    for d in /proc/[0-9]*; do
        pid="${d##*/}"
        # Never enumerate ourselves or our parent: the caller's next act is
        # `kill -9`, and an argv-matching predicate finding its own shell is a
        # trap this codebase has already hit twice.
        [ "$pid" = "$$" ] && continue
        [ "$pid" = "${PPID:-0}" ] && continue

        cwd="$(readlink "$d/cwd" 2>/dev/null)" || continue
        [ -n "$cwd" ] || continue
        case "$cwd" in
            "$root"|"$root"/*) ;;
            *) continue ;;
        esac

        comm="$(cat "$d/comm" 2>/dev/null)" || continue
        case "$comm" in
            titan_hcl|titan_hcl_api|guardian_hcl|titan:*) printf '%s\n' "$pid" ;;
        esac
    done
}
