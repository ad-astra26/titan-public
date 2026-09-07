"""Audio modality declaration for SensoryHub."""
from . import SensoryModality, TargetSpec, ModulationSpec

MODALITY = SensoryModality(
    name="audio",
    msg_types={"SENSE_AUDIO"},
    payload_key="features_15d",
    feature_groups={
        "physical": 5, "pattern": 5, "temporal": 5,
    },
    target_map={
        "physical": TargetSpec(
            target="outer_body",
            index_remap={0: 4, 1: 1, 3: 2, 4: 0},  # NOTE: dim3 ← source[2] (rhythm, not [3])
            clamp=0.05,
            strength_multiplier=1.0,
        ),
        "pattern": TargetSpec(
            target="outer_mind_feeling",
            index_remap={5: 0, 6: 1, 7: 2, 8: 3, 9: 4},  # Feeling[5:10] ← pattern[0:5]
            clamp=0.04,
            strength_multiplier=0.8,
        ),
    },
    modulations=[
        ModulationSpec("temporal", 3, "outer_body", 3, 0.5, 0.03),  # spectral_flux → entropy
        ModulationSpec("temporal", 0, "outer_body", 1, 0.5, 0.03),  # attack → proprioception
    ],
    self_strength=0.04,
    external_strength=0.025,
    creation_nudge_self=0.03,
    creation_nudge_external=0.015,
)
