from enum import Enum
from typing import List


class Scenario(str, Enum):
    ABSTRACT = "Abstract Descriptions"
    SPATIAL = "Complex Spatial Relations"
    MULTI = "Multi-Element Scenes"
    FINE = "Fine-Grained Appearance"
    TEMPORAL = "Temporal Consistency"
    HYBRID = "Stylistic Hybrids"
    CAUSAL = "Causality & Physics"
    CAMERA = "Camera Motion"
    INTERACT = "Object Interaction"
    TRANSITION = "Scene Transitions"
    NORMAL = "Non-Difficult"  # optional fallback for out-of-scope prompts


SCENARIO_LABELS_10: List[str] = [
    Scenario.ABSTRACT.value,
    Scenario.SPATIAL.value,
    Scenario.MULTI.value,
    Scenario.FINE.value,
    Scenario.TEMPORAL.value,
    Scenario.HYBRID.value,
    Scenario.CAUSAL.value,
    Scenario.CAMERA.value,
    Scenario.INTERACT.value,
    Scenario.TRANSITION.value,
]

SCENARIO_LABELS_11: List[str] = SCENARIO_LABELS_10 + [Scenario.NORMAL.value]

# Short operational definitions used for routing and policy conditioning.
SCENARIO_DEFS = {
    Scenario.ABSTRACT.value: (
        "Abstract or metaphorical intent that is underspecified for direct visual grounding. "
        "Refinement should concretize visualizable elements while preserving the intended tone."
    ),
    Scenario.SPATIAL.value: (
        "Complex 3D layouts or relative spatial relations (left/right/front/behind, depth, occlusion). "
        "Refinement should make positions, distances, orientations, and layout constraints explicit."
    ),
    Scenario.MULTI.value: (
        "Multiple salient entities and/or structured scene composition without necessarily requiring interaction. "
        "Refinement should enumerate entities and stabilize their arrangement and roles."
    ),
    Scenario.FINE.value: (
        "Fine-grained appearance constraints (identity, texture, material, small details). "
        "Refinement should specify attributes precisely and keep them consistent."
    ),
    Scenario.TEMPORAL.value: (
        "Long-range temporal dynamics or continuity across frames. "
        "Refinement should segment events into stages and enforce temporal consistency cues."
    ),
    Scenario.HYBRID.value: (
        "Stylistic mixtures or cross-domain aesthetic constraints. "
        "Refinement should describe style components and how they combine, without adding new content."
    ),
    Scenario.CAUSAL.value: (
        "Causality or physical plausibility constraints (forces, collisions, cause-effect). "
        "Refinement should clarify causal order and physical interactions."
    ),
    Scenario.CAMERA.value: (
        "Explicit cinematic specification (camera motion, viewpoint, lens, framing). "
        "Refinement should formalize shot language and camera trajectory if implied."
    ),
    Scenario.INTERACT.value: (
        "Multi-entity interactions (contact, communication, coordinated actions). "
        "Refinement should make participants, roles, and interaction steps explicit."
    ),
    Scenario.TRANSITION.value: (
        "Scene transitions or multi-scene narratives. "
        "Refinement should define segment boundaries and transition cues while preserving intent."
    ),
}


def get_scenario_labels(include_non_difficult: bool = False) -> List[str]:
    """
    Return scenario tags used by the Router.
    - include_non_difficult=False: force one of the 10 complex-scenario tags
    - include_non_difficult=True : allow an extra fallback label 'non-difficult'
    """
    return SCENARIO_LABELS_11 if include_non_difficult else SCENARIO_LABELS_10


SCENARIO_LABELS = SCENARIO_LABELS_10


assert len(SCENARIO_LABELS_10) == 10
assert len(set(SCENARIO_LABELS_10)) == 10
assert SCENARIO_LABELS_11[-1] == Scenario.NORMAL.value
