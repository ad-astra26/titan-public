"""agno torch-ectomy regression guard."""


def _src(path):
    return open(path, encoding="utf-8").read()


def test_prehook_does_not_import_torch():
    src = _src("titan_hcl/modules/agno_hooks.py")
    # The pre-hook must not `import torch` (it did at line ~461 pre).
    assert "\n        import torch\n" not in src, \
        "agno pre-hook must not import torch"


def test_prehook_no_local_encode_or_projection():
    src = _src("titan_hcl/modules/agno_hooks.py")
    # No local embed/projection in agno — that's what built the torch SageEncoder.
    assert "action_embedder.encode(" not in src, "agno must not encode locally"
    assert "projection_layer(" not in src, "agno must not run the torch projection"
