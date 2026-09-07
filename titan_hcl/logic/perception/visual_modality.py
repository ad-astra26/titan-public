"""Visual modality declaration for SensoryHub."""
from . import SensoryModality, TargetSpec, ModulationSpec

MODALITY = SensoryModality(
    name="visual",
    msg_types={"SENSE_VISUAL"},
    payload_key="features_30d",
    feature_groups={
        "physical": 5, "pattern": 5, "spatial": 5,
        "semantic": 5, "journey": 5, "resonance": 5,
    },
    target_map={
        "physical": TargetSpec(
            target="outer_body",
            index_remap={0: 4, 1: 1, 3: 3, 4: 0},  # target_dim: source_idx
            clamp=0.05,
            strength_multiplier=1.0,
        ),
        "pattern": TargetSpec(
            target="outer_mind_feeling",
            index_remap={5: 0, 6: 1, 7: 2, 8: 3, 9: 4},  # Feeling[5:10] ← pattern[0:5]
            clamp=0.04,
            strength_multiplier=0.8,
        ),
        "semantic": TargetSpec(
            target="outer_mind_feeling",
            index_remap={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},  # Thinking[0:5] ← semantic[0:5]
            clamp=0.03,
            strength_multiplier=0.6,
        ),
    },
    modulations=[
        ModulationSpec("spatial", 2, "outer_body", 3, 0.5, 0.03),  # dispersion → entropy
        ModulationSpec("spatial", 3, "outer_body", 1, 0.5, 0.03),  # direction → proprioception
    ],
    self_strength=0.04,
    external_strength=0.025,
    creation_nudge_self=0.03,
    creation_nudge_external=0.015,
)
