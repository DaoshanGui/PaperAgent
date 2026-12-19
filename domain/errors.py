"""Domain failures keep their previous ValueError/RuntimeError handlers."""


class PaperAgentError(Exception):
    """Base class for failures the application can report to a caller."""


class InvalidData(PaperAgentError, ValueError):
    """Invalid user data, model output or saved record."""


class ExecutionError(PaperAgentError, RuntimeError):
    """A dependency could not complete a requested operation."""
