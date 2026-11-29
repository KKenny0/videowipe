"""Request failures shared by the server workflow and media helpers."""

from http import HTTPStatus


class RequestError(Exception):
    def __init__(self, status_code: int, detail: str | None) -> None:
        self.detail = HTTPStatus(status_code).phrase if detail is None else detail
        super().__init__(f"{status_code}: {self.detail}")
        self.status_code = status_code
