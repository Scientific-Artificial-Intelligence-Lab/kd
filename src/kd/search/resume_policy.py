
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from kd.search.run_spec import (
    CONFIG_CANON_SCHEME,
    canonicalize_config,
)

if TYPE_CHECKING:
    from kd.search.descriptor import ResumeTier
    from kd.search.protocol import FacadeWiringContract

logger = logging.getLogger(__name__)

__all__ = [
    "check_resume_config",
    "config_artifact_overlay",
    "resolve_field_tier",
]





_PHANTOM_KEYS: Final[frozenset[str]] = frozenset({"algorithm"})




_SEED_FIELD: Final[str] = "seed"





_MAX_FIELD_VALUE_CHARS: Final[int] = 600


class _Missing:

    __slots__ = ()

    def __repr__(self) -> str:
        return "<MISSING>"


_MISSING: Final[_Missing] = _Missing()


def config_artifact_overlay(
    canon: dict[str, Any], keys: frozenset[str], artifacts: object
) -> dict[str, Any]:
    if not keys or not isinstance(artifacts, Mapping):
        return canon
    for key in keys:
        if key in artifacts:
            canon[key] = artifacts[key]
    return canon


def resolve_field_tier(
    plugin_cls: type[FacadeWiringContract], field: str
) -> ResumeTier:
    from kd.core.platform.sketch_compile import SKETCH_CONFIG_KEY
    from kd.data.denoising import DENOISE_CONFIG_KEY



    from kd.search.registry import (
        COMPONENT_DEPENDENCIES_CONFIG_KEY,
        DERIVATIVE_PROVIDER_CONFIG_KEY,
        EXTENSION_CONFIG_KEY,
    )

    if field in (
        SKETCH_CONFIG_KEY,
        DENOISE_CONFIG_KEY,
        EXTENSION_CONFIG_KEY,
        DERIVATIVE_PROVIDER_CONFIG_KEY,
        COMPONENT_DEPENDENCIES_CONFIG_KEY,
    ):
        return "identity_breaking"
    for knob in plugin_cls.descriptor.knobs:
        if knob.name == field:
            return knob.resume_tier
    if field in plugin_cls.descriptor.identity_breaking_fields:
        return "identity_breaking"
    return "init_only"


def _short(value: object) -> str:
    text = repr(value)
    if len(text) > _MAX_FIELD_VALUE_CHARS:
        return text[: _MAX_FIELD_VALUE_CHARS - 3] + "..."
    return text


def _change_detail(
    field: str, tier: ResumeTier, stored: object, live: object
) -> dict[str, object]:
    stored_missing = stored is _MISSING
    live_missing = live is _MISSING
    return {
        "field": field,
        "tier": tier,
        "stored": None if stored_missing else _short(stored),
        "live": None if live_missing else _short(live),
        "stored_missing": stored_missing,
        "live_missing": live_missing,
    }


def _render_change(field: str, stored: object, live: object) -> str:
    from kd.data.denoising import DENOISE_CONFIG_KEY

    if field == DENOISE_CONFIG_KEY and stored is _MISSING:
        return (
            f"{field} (the checkpoint searched the data as given, this fit would "
            "search a denoised copy; denoise=False continues it)"
        )
    if field == DENOISE_CONFIG_KEY and live is _MISSING:
        return (
            f"{field} (the checkpoint searched a denoised copy, this fit would "
            "search the data as given; denoise=True continues it)"
        )
    if stored is _MISSING:
        return f"{field} (present only in the live config, absent from the checkpoint)"
    if live is _MISSING:
        return f"{field} (present only in the checkpoint, absent from the live config)"
    return f"{field} (stored {_short(stored)} -> live {_short(live)})"


def _passable_fields(
    plugin_cls: type[FacadeWiringContract], details: list[dict[str, object]]
) -> list[str]:

    from kd.search.config_fields import field_specs

    routes = {
        spec["name"]: "" if spec["settable_from"] == "json" else " (set from Python)"
        for spec in field_specs(plugin_cls)
        if spec["settable_from"] != "facade"
    }
    return [
        f"{detail['field']}{routes[str(detail['field'])]}"
        for detail in details
        if detail["field"] in routes and not detail["stored_missing"]
    ]


def _init_remedy(details: list[dict[str, object]]) -> str:
    if any(detail["stored_missing"] or detail["live_missing"] for detail in details):


        return (
            "This checkpoint predates or postdates the current kd config "
            "schema; start a fresh fit / new lineage."
        )
    if [detail["field"] for detail in details] == ["library_fingerprint"]:
        return (
            "KD computes this field from the terms; if the terms are the same, "
            "start a fresh fit."
        )
    return (
        "These fields can only be set on a fresh fit; drop resume_from or revert them."
    )


def _build_message(
    algorithm: str,
    identity_changes: list[str],
    init_changes: list[str],
    init_remedy: str,
    passable: list[str],
) -> str:
    segments: list[str] = []
    if identity_changes:


        here = (
            f"This version resumes it only with the stored value of "
            f"{', '.join(passable)}, if it accepts that for your data. "
            if passable
            else ""
        )
        segments.append(
            "identity_breaking field(s) changed vs the checkpoint: "
            + ", ".join(identity_changes)
            + ". A science-identity change starts a new lineage: this checkpoint "
            "cannot be resumed under the new config. The KD version that wrote it "
            f"resumes it with the original arguments. {here}Otherwise run a fresh "
            "fit in a new checkpoint directory."
        )
    if init_changes:
        segments.append(
            "init_only field(s) changed vs the checkpoint: "
            + ", ".join(init_changes)
            + ". "
            + init_remedy
        )
    return f"resume config mismatch for algorithm {algorithm!r}: " + " ".join(segments)


def check_resume_config(
    stored_config: object,
    stored_scheme: object,
    *,
    algorithm: str,
    plugin_cls: type[FacadeWiringContract],
    live_config: dict[str, Any],
    live_artifacts: Mapping[str, Any] | None = None,
    reseed: bool = False,
) -> None:



    if stored_config is None:
        _refuse_identity_without_snapshot(algorithm, live_config)
        return



    if stored_scheme != CONFIG_CANON_SCHEME:
        raise ValueError(
            "resume config mismatch: checkpoint config_canon_scheme "
            f"{stored_scheme!r} is not readable by this kd build (expected "
            f"{CONFIG_CANON_SCHEME!r}); cannot verify resume safety."
        )
    if not isinstance(stored_config, dict):
        raise ValueError(
            "not a kd checkpoint payload: stored 'config' must be a dict, "
            f"got {type(stored_config).__name__}"
        )






    live_canon = config_artifact_overlay(
        canonicalize_config(dict(live_config)),
        plugin_cls.descriptor.config_artifact_keys,
        live_artifacts,
    )

    identity_changes: list[str] = []
    init_changes: list[str] = []
    resume_safe_changes: list[str] = []

    reseed_change: str | None = None


    identity_detail: list[dict[str, object]] = []
    init_detail: list[dict[str, object]] = []

    fields = (set(stored_config) | set(live_canon)) - _PHANTOM_KEYS
    for field in sorted(fields):
        stored_val = stored_config.get(field, _MISSING)
        live_val = live_canon.get(field, _MISSING)
        if stored_val == live_val:
            continue





        if (
            reseed
            and field == _SEED_FIELD
            and stored_val is not _MISSING
            and live_val is not _MISSING
        ):
            reseed_change = _render_change(field, stored_val, live_val)
            continue
        tier = resolve_field_tier(plugin_cls, field)
        rendered = _render_change(field, stored_val, live_val)
        if tier == "resume_safe":
            resume_safe_changes.append(rendered)
            continue
        detail = _change_detail(field, tier, stored_val, live_val)
        if tier == "identity_breaking":
            identity_changes.append(rendered)
            identity_detail.append(detail)
        else:
            init_changes.append(rendered)
            init_detail.append(detail)

    if not identity_changes and not init_changes:



        if reseed_change is not None:
            logger.info(
                "resume config accepted for algorithm %r: branch (reseed=True) "
                "carries a new seed: %s",
                algorithm,
                reseed_change,
            )
        if resume_safe_changes:
            logger.info(
                "resume config accepted for algorithm %r: resume_safe field(s) "
                "changed: %s",
                algorithm,
                ", ".join(resume_safe_changes),
            )
        return

    raise _tier_error(
        _build_message(
            algorithm,
            identity_changes,
            init_changes,
            _init_remedy(init_detail),
            _passable_fields(plugin_cls, identity_detail),
        ),
        identity_detail + init_detail,
    )


def _refuse_identity_without_snapshot(
    algorithm: str, live_config: Mapping[str, Any]
) -> None:
    from kd.data.denoising import DENOISE_CONFIG_KEY
    from kd.search.registry import (
        COMPONENT_DEPENDENCIES_CONFIG_KEY,
        DERIVATIVE_PROVIDER_CONFIG_KEY,
        EXTENSION_CONFIG_KEY,
    )

    fields = [
        key
        for key in (
            DENOISE_CONFIG_KEY,
            EXTENSION_CONFIG_KEY,
            DERIVATIVE_PROVIDER_CONFIG_KEY,
            COMPONENT_DEPENDENCIES_CONFIG_KEY,
        )
        if key in live_config
    ]
    if not fields:
        return
    raise _tier_error(
        _build_message(
            algorithm,
            [_render_change(key, _MISSING, live_config[key]) for key in fields],
            [],
            "",
            [],
        ),
        [
            _change_detail(key, "identity_breaking", _MISSING, live_config[key])
            for key in fields
        ],
    )


def _tier_error(message: str, details: list[dict[str, object]]) -> ValueError:
    err = ValueError(message)
    setattr(err, "changes", tuple(details))
    return err
