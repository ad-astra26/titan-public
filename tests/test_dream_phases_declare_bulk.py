"""Periodic dream-cycle work must declare itself BULK; operator-triggered work must not.

`bulk_lane()` marks WRITEs from the calling thread as BULK so they yield to interactive
(chat-path) work on the single synthesis writer thread. Before this it had exactly ONE call
site — inside the export loop — so the heaviest dream-cycle phases submitted into the
INTERACTIVE lane and competed head-on with chat.

🔑 **Why only two phases, and not the whole dream sequence.** A refused BULK op RAISES
`WriterQueueFull` (`writer.py:_admit`) rather than dropping silently, so a deferral is visible —
but it is still a deferral, and only work that is genuinely re-runnable may be deferred. Two
phases assert that in their own comments: `presence_rollup` (*"idempotent; raw atoms retained"*)
and `fork_gc` (a GC sweep is re-runnable by definition). `consolidation`, `procedural_miner` and
`skill_verify` were NOT verified idempotent and are deliberately left interactive — *fixing a
shared root does not entitle you to claim every site that shares the symptom.*

⚠️ **The negative is the load-bearing half.** The admin-triggered `fork_gc.sweep` serves a
request an operator is blocked on. Deferring that would be a regression dressed as an
optimisation, so this file fails if it ever becomes BULK.
"""
import ast
import pathlib

SRC = (pathlib.Path(__file__).resolve().parents[1]
       / "titan_hcl" / "modules" / "synthesis_worker.py")


def _calls_inside_bulk_lane(tree):
    """Every call appearing lexically inside a `with bulk_lane():` block."""
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if not any(isinstance(i.context_expr, ast.Call)
                   and getattr(i.context_expr.func, "id", None) == "bulk_lane"
                   for i in node.items):
            continue
        for inner in ast.walk(node):
            if isinstance(inner, ast.Call):
                f = inner.func
                name = getattr(f, "attr", None) or getattr(f, "id", None)
                if name:
                    found.add(name)
    return found


def test_the_dream_gc_sweep_is_bulk():
    """THE CLAIM: the periodic sweep yields to chat."""
    inside = _calls_inside_bulk_lane(ast.parse(SRC.read_text()))
    assert "sweep" in inside, (
        "the dream-cycle fork_gc.sweep is not inside a bulk_lane() block — it submits "
        "into the INTERACTIVE lane and competes head-on with chat on the single writer")


def test_the_presence_rollup_fold_is_bulk():
    inside = _calls_inside_bulk_lane(ast.parse(SRC.read_text()))
    assert "fold" in inside, (
        "presence_rollup.fold is not BULK, though its own comment states it is idempotent")


def test_the_ADMIN_triggered_sweep_is_NOT_bulk():
    """The negative. An operator is blocked on this response."""
    src = SRC.read_text()
    admin = src.index("report = fork_gc.sweep(dry_run=dry_run)")
    window = src[max(0, admin - 900):admin]
    # the admin call must NOT be the one inside a bulk_lane block
    assert "with bulk_lane():" not in window.split("_dseq_y.phase")[-1], (
        "the admin-triggered fork_gc sweep became BULK — deferring a request an operator "
        "is blocked on is a regression, not an optimisation")


def test_the_boot_recompute_is_NOT_bulk():
    """Also negative: a refusal at boot would silently skip the groundedness migration
    the comment says must happen 'immediately on deploy'."""
    src = SRC.read_text()
    i = src.index("recompute_population_groundedness(")
    window = src[max(0, i - 500):i]
    assert "with bulk_lane():" not in window, (
        "the boot groundedness recompute became BULK — a refusal there skips the "
        "migration that is supposed to land immediately on deploy")


def test_unverified_phases_stay_interactive():
    """consolidation / procedural_miner / skill_verify were never shown idempotent."""
    inside = _calls_inside_bulk_lane(ast.parse(SRC.read_text()))
    assert "run" not in inside, (
        "consolidation_pass.run() became BULK without its idempotency being established — "
        "a deferred concept-synthesis pass is only safe if the next pass redoes it")
