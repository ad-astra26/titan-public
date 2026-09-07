"""titan_hcl.logic.sage — The Sage Pipeline: research, decision-making, and safety."""

__all__ = [
    "SageGuardian",
    "StealthSageResearcher",
]


def __getattr__(name: str):
    if name == "SageGuardian":
        from .guardian import SageGuardian
        return SageGuardian
    if name == "StealthSageResearcher":
        from .researcher import StealthSageResearcher
        return StealthSageResearcher
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
