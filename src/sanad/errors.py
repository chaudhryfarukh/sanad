"""Error types the API layer maps to HTTP responses."""


class SanadError(Exception):
    """Base class for errors that carry a user-facing message."""


class UnsupportedDocument(SanadError):
    """The upload is not a readable PDF, DOCX, TXT or Markdown file."""


class DocumentTooLarge(SanadError):
    """The upload exceeds a configured size or page limit."""


class EmptyDocument(SanadError):
    """The document parsed but contains no extractable text (e.g. a scan)."""


class DocumentNotFound(SanadError):
    pass


class OriginalMissing(SanadError):
    """The document's upload was not kept, so it cannot be extracted again."""


class Unauthorized(SanadError):
    """The server has an API key and the request did not carry it."""


class RateLimited(SanadError):
    def __init__(self, retry_after: int) -> None:
        super().__init__(f"too many requests; try again in {retry_after} s")
        self.retry_after = retry_after


class AnswerUnavailable(SanadError):
    """The answering backend failed; retrieval itself still works."""
