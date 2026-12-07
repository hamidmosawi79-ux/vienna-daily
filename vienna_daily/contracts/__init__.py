"""Stage contracts: the versioned models data must match when it crosses a stage boundary
(docs/adr/0004). Every model in CONTRACTS has a committed JSON Schema snapshot in
docs/contracts/ (devtools/contract_schemas)."""

from vienna_daily.contracts.base import Contract, ContractError, validate
from vienna_daily.contracts.clip import ClipRecord, MediaInfo
from vienna_daily.contracts.fact import (
    CONTENT_FIELDS,
    ROW_CONTENT_FIELDS,
    FactFile,
    FactVerification,
    SourceRef,
    StoredFact,
    canonical_content,
    content_sha256,
    fact_file_path,
    read_fact_file,
    write_fact_file,
)
from vienna_daily.contracts.overlay import OverlayText
from vienna_daily.contracts.publish import (
    PublishJob,
    PublishReceipt,
    PublishRecord,
    PublishResult,
    publish_key,
)
from vienna_daily.contracts.render import RenderProfile, SafeZone, TextTiming
from vienna_daily.contracts.render_manifest import QaCheck, RenderedShot, RenderManifest
from vienna_daily.contracts.run import ConfigRef, FileRef, RunManifest
from vienna_daily.contracts.scenes import (
    CropWindow,
    PlanClip,
    ProfilePick,
    Shot,
    ShotPlan,
    ShotPlanDecision,
    ShotReject,
    ShotScores,
    UsableArea,
)

# Every contract model; nested ones too, so a change to them also needs a version bump.
CONTRACTS: tuple[type[Contract], ...] = (
    ClipRecord,
    ConfigRef,
    CropWindow,
    FactFile,
    FactVerification,
    FileRef,
    MediaInfo,
    OverlayText,
    PlanClip,
    ProfilePick,
    PublishJob,
    PublishReceipt,
    PublishRecord,
    PublishResult,
    QaCheck,
    RenderManifest,
    RenderProfile,
    RenderedShot,
    RunManifest,
    SafeZone,
    Shot,
    ShotPlan,
    ShotPlanDecision,
    ShotReject,
    ShotScores,
    SourceRef,
    StoredFact,
    TextTiming,
    UsableArea,
)

__all__ = [
    "CONTENT_FIELDS",
    "CONTRACTS",
    "ROW_CONTENT_FIELDS",
    "ClipRecord",
    "ConfigRef",
    "Contract",
    "ContractError",
    "CropWindow",
    "FactFile",
    "FactVerification",
    "FileRef",
    "MediaInfo",
    "OverlayText",
    "PlanClip",
    "ProfilePick",
    "PublishJob",
    "PublishReceipt",
    "PublishRecord",
    "PublishResult",
    "QaCheck",
    "RenderManifest",
    "RenderProfile",
    "RenderedShot",
    "RunManifest",
    "SafeZone",
    "Shot",
    "ShotPlan",
    "ShotPlanDecision",
    "ShotReject",
    "ShotScores",
    "SourceRef",
    "StoredFact",
    "TextTiming",
    "UsableArea",
    "canonical_content",
    "content_sha256",
    "fact_file_path",
    "publish_key",
    "read_fact_file",
    "validate",
    "write_fact_file",
]
