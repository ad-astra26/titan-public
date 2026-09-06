"""A `sev=0.00` impasse is DETECTED but must not be BROADCAST.

**What severity 0.00 actually means.** `detect_impasse` fires "stuck" when no
transition in the window cleared `PROGRESS_REWARD_THRESHOLD` (0.05), and then::

    severity = 1.0 - (count(reward > 0.01) / len(recent))

So **sev=0.00 says every transition in the window cleared the 0.01 liveness bar**
— the consumer is producing steady small rewards. It is moving, just below the
progress bar. Broadcasting that as an impasse to the frontend event stream, once
per detection pass, is noise about a consumer that is working.

**The floor is on EMISSION only, never on DETECTION.** `verify_impasse_resolution`
reads `detect_impasse(...) is None` as *"the impasse cleared → CONFIRMED, with a
positive reward"*. Gating detection would fabricate resolutions for impasses that
never cleared — a far worse defect than the noise it would silence. The detector
is untouched; only the broadcast + the META-CGN producer-#9 emit are gated.

**Why `> 0.0` and not a tuned constant.** Any other value would be arbitrary.
`severity > 0.0` means *at least one transition in the window failed even the
0.01 liveness bar* — the first actual sign of inactivity. With the live window
that is 1/N, so the floor scales with the window instead of being a magic number.

Maker-decided 2026-09-06 ("keep both thresholds, add a severity floor on
emission"). Live evidence: `language stuck (sev=0.00)` fired 2.5 minutes after a
cold T1 boot, before any reward could exist.
"""
from titan_hcl.modules import cgn_worker


class _CGN:
    def __init__(self, impasse):
        self._consumers = {"language": object()}
        self._impasse = impasse
        self.detect_calls = 0

    def detect_impasse(self, consumer):
        self.detect_calls += 1
        return self._impasse


class _Q:
    def __init__(self):
        self.sent = []

    def put(self, msg, *a, **kw):
        self.sent.append(msg)

    def put_nowait(self, msg):
        self.sent.append(msg)


def _run(severity):
    cgn = _CGN({"type": "stuck", "severity": severity, "consumer": "language"})
    q = _Q()
    cgn_worker._check_impasses(cgn, q, "cgn")
    return cgn, q


def _impasse_msgs(q):
    return [m for m in q.sent
            if isinstance(m, dict) and m.get("type") == "CGN_IMPASSE"]


def test_a_zero_severity_impasse_is_not_broadcast():
    """THE CLAIM: nothing in the window failed the liveness bar → no telemetry."""
    cgn, q = _run(0.0)
    assert cgn.detect_calls == 1, "detection must still run — verify_impasse_resolution depends on it"
    assert _impasse_msgs(q) == [], (
        "a sev=0.00 impasse means EVERY transition cleared the 0.01 liveness bar "
        "— the consumer is moving, and broadcasting it as stuck is noise")


def test_a_real_impasse_is_still_broadcast():
    """The negative: the floor must not silence the signal it exists to preserve."""
    _, q = _run(1.0)
    msgs = _impasse_msgs(q)
    assert len(msgs) == 1, "a fully-dead window must still broadcast CGN_IMPASSE"
    assert msgs[0]["payload"]["severity"] == 1.0


def test_the_smallest_real_signal_still_broadcasts():
    """One dead transition in a window of 20 → severity 0.05, and it must pass.

    The floor is `> 0.0`, not a tuned band: the FIRST sign of actual inactivity
    is enough to report.
    """
    _, q = _run(0.05)
    assert len(_impasse_msgs(q)) == 1, (
        "severity 0.05 is one dead transition in a 20-window — a real signal")


def test_the_worker_still_calls_the_detector_at_every_severity():
    """The floor suppresses the BROADCAST, not the detection pass."""
    for sev in (0.0, 0.05, 1.0):
        cgn, _ = _run(sev)
        assert cgn.detect_calls == 1, (
            f"severity {sev}: detect_impasse must be called regardless — the "
            f"floor belongs on emission only")


def test_the_detector_itself_has_no_severity_gate():
    """🔒 The invariant that makes the floor safe, checked where it lives.

    `verify_impasse_resolution` treats `detect_impasse(...) is None` as
    *"impasse cleared → CONFIRMED, with a positive reward"*. A severity gate
    inside `detect_impasse` would therefore make every low-severity impasse read
    as RESOLVED and manufacture confirmations for rules nothing tested — strictly
    worse than the noise the floor removes.

    ⚠️ Written after the first version of this guard failed its own sabotage: it
    counted calls to the detector, which stays 1 whether or not the RESULT is
    discarded, so it could not distinguish the safe shape from the forbidden one.
    This checks the detector's own source for a severity-conditioned return.
    """
    import ast
    import inspect
    import textwrap
    from titan_hcl.logic.cgn import ConceptGroundingNetwork

    src = textwrap.dedent(
        inspect.getsource(ConceptGroundingNetwork.detect_impasse))
    # No `return None` may be guarded by a severity comparison inside the
    # detector. Severity is COMPUTED here; it must never decide the outcome.
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.If):
            continue
        test_src = ast.unparse(node.test)
        if "severity" not in test_src:
            continue
        returns_none = any(
            isinstance(n, ast.Return)
            and (n.value is None
                 or (isinstance(n.value, ast.Constant) and n.value.value is None))
            for n in ast.walk(node))
        assert not returns_none, (
            f"detect_impasse returns None under a severity condition "
            f"({test_src!r}) — verify_impasse_resolution would read that as "
            f"'impasse cleared' and CONFIRM a rule nothing tested")
