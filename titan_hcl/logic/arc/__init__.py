"""titan_hcl/logic/arc — ARC-AGI-3 Interactive Reasoning Adapter."""
from .grid_perception import GridPerception
from .action_mapper import ActionMapper
from .api_client import ArcSDKBridge, Frame
from .session import ArcSession, EpisodeResult, SessionReport, HAOVTracker, Hypothesis
from .state_memory import StateActionMemory
from .forward_model import ForwardModel

__all__ = [
    "GridPerception", "ActionMapper", "ArcSDKBridge", "Frame",
    "ArcSession", "EpisodeResult", "SessionReport", "StateActionMemory",
    "ForwardModel", "HAOVTracker", "Hypothesis",
]
