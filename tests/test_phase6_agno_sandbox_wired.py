"""amendment — coding_sandbox ToolPlug wired locally in agno."""
from titan_hcl.modules.agno_worker import _build_local_tool_plugs
from titan_hcl.synthesis.plugs import ToolCall


class _CaptureQueue:
    """Stand-in send_queue: captures the TIMECHAIN_COMMIT the plug emits."""

    def __init__(self):
        self.items = []

    def put(self, msg):
        self.items.append(msg)


def test_agno_builds_coding_sandbox_plug():
    plugs = _build_local_tool_plugs(_CaptureQueue())
    assert "coding_sandbox" in plugs, "agno must wire coding_sandbox locally"
    assert plugs["coding_sandbox"].tool_id == "coding_sandbox"


_PROBE = """
import sys
from titan_hcl.modules.agno_worker import _build_local_tool_plugs
class Q:
    def put(self, msg): pass
plugs = _build_local_tool_plugs(Q())
print("PLUGS=" + ",".join(sorted(plugs)))
print("TORCH=" + ",".join(sorted(m for m in ("torch", "torchrl", "tensordict") if m in sys.modules)))
"""


def test_agno_plug_is_torch_free(tmp_path):
    """Wiring the sandbox must not drag torch into agno — asked of a FRESH interpreter."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TITAN_DATA_DIR=str(tmp_path), PYTHONPATH=str(repo))
    out = subprocess.run([sys.executable, "-c", _PROBE], cwd=repo, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-600:]
    assert "PLUGS=coding_sandbox" in out.stdout            # the probe really built the plug
    assert "TORCH=\n" in out.stdout, f"wiring coding_sandbox loaded: {out.stdout}"


def test_coding_sandbox_executes_and_anchors():
    q = _CaptureQueue()
    plug = _build_local_tool_plugs(q)["coding_sandbox"]
    result = plug.invoke(ToolCall(tool_id="coding_sandbox", args={"code": "print(6 * 7)"}))
    assert result.success, f"sandbox should run trivial code: {result.result_summary}"
    assert "42" in result.result_summary
    # The procedural fork TX must anchor via the canonical write path.
    assert any(m.get("type") == "TIMECHAIN_COMMIT" or "timechain" in str(m.get("dst", "")).lower()
               for m in q.items), "tool-call must anchor a procedural TX"
