"""Regression test for Guardian module-cleanup deadlock."""
import inspect


def test_guardian_cleanup_uses_cancel_join_thread():
    """Static check: Guardian's cleanup chain must use cancel_join_thread() and must NOT call plain join_thread()."""
    from titan_hcl import guardian_hcl as guardian

    src_cleanup = inspect.getsource(guardian.Guardian._cleanup_module)
    src_finalize = inspect.getsource(guardian.Guardian._finalize_module_cleanup)

    # _cleanup_module must call _finalize_module_cleanup in every code path
    # (one call site is sufficient since both branches fall through to it)
    cleanup_code_only = "\n".join(
        line.split("#", 1)[0] for line in src_cleanup.splitlines()
    )
    assert "self._finalize_module_cleanup(info, name)" in cleanup_code_only, (
        "_cleanup_module must call _finalize_module_cleanup — otherwise the "
        "queue-cleanup invariant (cancel_join_thread + state reset) is bypassed"
    )

    # _finalize_module_cleanup must call cancel_join_thread on BOTH queues
    finalize_code_only = "\n".join(
        line.split("#", 1)[0] for line in src_finalize.splitlines()
    )
    assert "info.queue.cancel_join_thread()" in finalize_code_only, (
        "_finalize_module_cleanup must call info.queue.cancel_join_thread()"
    )
    assert "info.send_queue.cancel_join_thread()" in finalize_code_only, (
        "_finalize_module_cleanup must call info.send_queue.cancel_join_thread()"
    )

    # Must NOT call plain .join_thread() anywhere in the cleanup chain
    for src_name, code_only in (("_cleanup_module", cleanup_code_only),
                                 ("_finalize_module_cleanup", finalize_code_only)):
        residual = code_only.replace("cancel_join_thread()", "")
        assert ".join_thread()" not in residual, (
            f"{src_name} must NOT call plain .join_thread() — it deadlocks "
            "indefinitely when consumer is SIGKILL'd with phantom-FD pipes. "
            "Use cancel_join_thread() instead."
        )


if __name__ == "__main__":
    test_guardian_cleanup_uses_cancel_join_thread()
    print("OK")
