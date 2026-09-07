"""titan_hcl.probes — / per-module probes."""
from __future__ import annotations

from titan_hcl.probes.agno import agno_worker_probe
from titan_hcl.probes.cgn import cgn_probe
from titan_hcl.probes.cognitive import cognitive_worker_probe
from titan_hcl.probes.expression import expression_worker_probe
from titan_hcl.probes.meditation import meditation_probe
from titan_hcl.probes.memory import memory_probe
from titan_hcl.probes.observatory import observatory_probe
from titan_hcl.probes.output_verifier import output_verifier_probe
from titan_hcl.probes.social import social_worker_probe
from titan_hcl.probes.synthesis import synthesis_probe

__all__ = [
    "agno_worker_probe",
    "cgn_probe",
    "cognitive_worker_probe",
    "expression_worker_probe",
    "meditation_probe",
    "memory_probe",
    "observatory_probe",
    "output_verifier_probe",
    "social_worker_probe",
    "synthesis_probe",
]


# Convenience: name → probe_fn map for the 11H roster. Used
# the matrix-driven catalog wiring in titan_hcl.module_catalog and by
# tests that iterate over the canonical 10.
PROBE_REGISTRY: dict[str, object] = {
    "agno_worker":       agno_worker_probe,
    "cognitive_worker":  cognitive_worker_probe,
    "memory":            memory_probe,
    "cgn":               cgn_probe,
    "synthesis":         synthesis_probe,
    "observatory":       observatory_probe,
    "social_worker":     social_worker_probe,
    "expression_worker": expression_worker_probe,
    "meditation":        meditation_probe,
    "output_verifier":   output_verifier_probe,
}
