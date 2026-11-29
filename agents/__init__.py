"""TutorBot and QuizBot. The UI talks to them through StudyAssistant."""

__all__ = ["StudyAssistant"]


def __getattr__(name: str):
    # Lazy, so `python -m agents.agents` does not import the module twice
    # (once as a package member, once as __main__) and warn about it.
    if name == "StudyAssistant":
        from agents.agents import StudyAssistant

        return StudyAssistant
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
