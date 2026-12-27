"""Safe application-level generation errors."""


class AnswerError(Exception):
    """Base generation pipeline error."""


class AnswerFailed(AnswerError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class RunAlreadyExists(AnswerError):
    """The request cannot be started again."""


class EvidenceIntegrityError(AnswerError):
    """Retrieved evidence could not be safely validated."""


class RunPersistenceError(AnswerError):
    """Run state could not be durably recorded."""
