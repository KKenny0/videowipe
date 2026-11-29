"""Request validation for the local HTTP interface."""

from pydantic import BaseModel, Field, StrictInt

# These limits are part of the HTTP schema and are checked against the domain limits in tests.
MAX_SEGMENTS_PER_TRACK = 512
MAX_PROTECTION_REGIONS = 64


class ProtectionRequest(BaseModel):
    id: str = Field(pattern=r"^p_[a-zA-Z0-9_-]{1,64}$")
    bbox: tuple[StrictInt, StrictInt, StrictInt, StrictInt]
    segments: list[tuple[StrictInt, StrictInt]] = Field(min_length=1, max_length=MAX_SEGMENTS_PER_TRACK)


class ConfirmRequest(BaseModel):
    expected_revision: StrictInt | None = Field(default=None, ge=0)
    operation_id: str | None = Field(default=None, min_length=1, max_length=128)
    selected_ids: list[str] | None = None
    bbox_overrides: dict[
        str, tuple[StrictInt, StrictInt, StrictInt, StrictInt]
    ] | None = None
    segment_overrides: dict[str, list[tuple[StrictInt, StrictInt]]] | None = None
    protections: list[ProtectionRequest] | None = Field(default=None, max_length=MAX_PROTECTION_REGIONS)


class TrialRequest(ConfirmRequest):
    start_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    duration_seconds: float = Field(default=3, gt=0, le=5, allow_inf_nan=False)


class ReviewRequest(BaseModel):
    expected_revision: StrictInt = Field(ge=0)
    overrides: ConfirmRequest


class RetryRequest(BaseModel):
    operation_id: str = Field(min_length=1, max_length=128)


class PlaybackRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=128)
    trial_id: str | None = None


class ResultMarkRequest(BaseModel):
    result_revision: str
    frame_index: StrictInt = Field(ge=0)
    status: str = Field(pattern=r"^(seen|issue)$")
