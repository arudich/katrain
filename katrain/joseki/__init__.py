"""Encapsulated package for the Deep Joseki Teacher extension."""

__all__ = ["DeepJosekiScreen"]


def __getattr__(name: str):
    if name == "DeepJosekiScreen":
        from katrain.joseki.view import DeepJosekiScreen

        return DeepJosekiScreen
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
