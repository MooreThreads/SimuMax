"""Saved activation ownership records.

These helpers describe who owns a long-lived activation cache. They are the
semantic source for activation-cache dedup.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SavedTensorSpec:
    role: str
    size_bytes: int = 0
    owner: str = "module"
    lifetime: str = "forward_to_backward"
    dedup_key: Optional[str] = None
    save_policy: str = "saved"


INPUT_ALREADY_SAVED_POLICIES = {"already_saved"}


def init_saved_tensor_ownership(module) -> None:
    if not hasattr(module, "_saved_tensor_specs"):
        module._saved_tensor_specs = []


def add_saved_tensor_spec(
    module,
    *,
    role: str,
    size_bytes: int = 0,
    owner: str = "module",
    lifetime: str = "forward_to_backward",
    dedup_key: Optional[str] = None,
    save_policy: str = "saved",
):
    init_saved_tensor_ownership(module)
    spec = SavedTensorSpec(
        role=role,
        size_bytes=int(size_bytes or 0),
        owner=owner,
        lifetime=lifetime,
        dedup_key=dedup_key,
        save_policy=save_policy,
    )
    module._saved_tensor_specs.append(spec)
    return spec


def remove_saved_tensor_specs(
    module,
    *,
    role: Optional[str] = None,
    owner: Optional[str] = None,
    lifetime: Optional[str] = None,
    save_policy: Optional[str] = None,
) -> None:
    init_saved_tensor_ownership(module)
    module._saved_tensor_specs = [
        spec
        for spec in module._saved_tensor_specs
        if not (
            (role is None or spec.role == role)
            and (owner is None or spec.owner == owner)
            and (lifetime is None or spec.lifetime == lifetime)
            and (save_policy is None or spec.save_policy == save_policy)
        )
    ]


def mark_activation_input_already_saved(
    module,
    *,
    owner: str,
    size_bytes: int = 0,
    lifetime: str = "forward_to_backward",
    dedup_key: Optional[str] = None,
):
    return add_saved_tensor_spec(
        module,
        role="input",
        size_bytes=size_bytes,
        owner=owner,
        lifetime=lifetime,
        dedup_key=dedup_key,
        save_policy="already_saved",
    )


def mark_activation_input_already_saved_by_owner(
    module,
    owner: Optional[str],
    *,
    size_bytes: int = 0,
    lifetime: str = "module",
):
    if owner is None:
        return None
    return mark_activation_input_already_saved(
        module,
        owner=owner,
        size_bytes=size_bytes,
        lifetime=lifetime,
        dedup_key=f"{owner}:{id(module)}",
    )


def clear_activation_input_already_saved(module, *, owner: Optional[str] = None) -> None:
    remove_saved_tensor_specs(
        module,
        role="input",
        owner=owner,
        save_policy="already_saved",
    )


def clear_forward_saved_tensor_specs(module) -> None:
    remove_saved_tensor_specs(
        module,
        lifetime="forward_to_backward",
    )


def saved_tensor_specs(module, *, role: Optional[str] = None):
    init_saved_tensor_ownership(module)
    specs = list(module._saved_tensor_specs)
    if role is not None:
        specs = [spec for spec in specs if spec.role == role]
    return specs


def activation_input_already_saved(module) -> bool:
    return any(
        spec.role == "input" and spec.save_policy in INPUT_ALREADY_SAVED_POLICIES
        for spec in saved_tensor_specs(module)
    )


def activation_input_already_saved_bytes(module) -> int:
    bytes_by_key = {}
    anonymous_bytes = 0
    for spec in saved_tensor_specs(module, role="input"):
        if spec.save_policy not in INPUT_ALREADY_SAVED_POLICIES:
            continue
        if spec.dedup_key is None:
            anonymous_bytes += int(spec.size_bytes)
        else:
            bytes_by_key[spec.dedup_key] = max(
                int(spec.size_bytes),
                bytes_by_key.get(spec.dedup_key, 0),
            )
    return int(sum(bytes_by_key.values()) + anonymous_bytes)
