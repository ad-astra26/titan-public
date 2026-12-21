"""tests/test_topology_shm_writer.py — the TOPOLOGY_30D slot's declared shape."""


def test_topology_30d_registryspec_shape():
    from titan_hcl.core.state_registry import TOPOLOGY_30D
    assert TOPOLOGY_30D.shape == (30,)
    assert TOPOLOGY_30D.name == "topology_30d"
