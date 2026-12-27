#!/bin/bash
# Is this Titan's process alive? The one answer for every script: source it, don't write your own.
#
# Every Titan process gives itself a new name when it starts (setproctitle), and that REPLACES the command line. A
# `pgrep -f` for the interpreter, the venv path or a flag finds nothing, although the process runs: a watchdog
# reported "crashed" for a Titan who answered within 9 ms.
#
# THE RULE: match the process NAME with `pgrep -x`, never the command line with `pgrep -f`. `-x` cannot find the shell
# that runs the check either. The kernel cuts a name at 15 bytes; every name below is shorter.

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
# WHY THE FOLDER. The command line is replaced at startup (see above), so a clean-up that looked for it killed nothing
# and ended with 0. The name alone does not do either: two Titans may share a machine, and `pkill -x titan_hcl` would
# stop both. The folder a process runs in stays, and tells whose it is.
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
