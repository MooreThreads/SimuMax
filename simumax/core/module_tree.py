"""Module-tree traversal helpers for forward-driven SimuMax modules."""

from copy import deepcopy
from dataclasses import replace as dataclass_replace


def train(module, mode=True):
    module.training = bool(mode)
    for child in known_child_modules(module):
        train(child, mode)
    return module


def eval(module):
    return train(module, False)


def set_leaf_full_name(module, parent_name):
    for child, name in module.children_modules_names.items():
        child.full_name = parent_name + "." + name
        child.name = name
        set_leaf_full_name(child, child.full_name)


def get_root_module(module):
    current = module
    while getattr(current, "parent_module", None) is not None:
        current = current.parent_module
    return current


def is_last_leaf_in_root(module):
    root = get_root_module(module)
    leaf_nodes = getattr(root, "all_leaf_nodes", None)
    return bool(leaf_nodes) and leaf_nodes[-1] is module


def get_overlap_schedule_records(module):
    records = deepcopy(getattr(module, "_overlap_schedule_records", []))
    children = module_children(module)
    for child in children:
        if hasattr(child, "get_overlap_schedule_records"):
            records.extend(get_overlap_schedule_records(child))
    return records


def runtime_call_modules(module):
    if getattr(module, "is_leaf_module", False):
        return []
    return [
        record.module
        for record in getattr(module, "_runtime_records", []) or []
        if getattr(record, "kind", None) == "module" and record.module is not None
    ]


def module_children(module, include_unordered=True, prefer_runtime=True):
    if prefer_runtime:
        runtime_children = runtime_call_modules(module)
        if runtime_children:
            return list(runtime_children)

    ordered_children = list(getattr(module, "children_ordered_module", None) or [])
    if ordered_children:
        return ordered_children

    if include_unordered:
        return list(getattr(module, "children_modules", None) or [])
    return []


def forward_order_count(module):
    return len(module_children(module, include_unordered=False))


def forward_order_slice(module, start=0):
    return module_children(module, include_unordered=False)[start:]


def known_child_modules(module):
    children = list(getattr(module, "children_modules", None) or [])
    for child in list(getattr(module, "children_ordered_module", None) or []):
        if child not in children:
            children.append(child)
    return children


def module_runtime_stream(module, default="comp"):
    return getattr(module, "_runtime_stream", default)


def forward_runtime_records(module, iter_modules=None):
    modules = iter_modules(module) if iter_modules is not None else [module]
    records = []
    for item in modules:
        records.extend(getattr(item, "_runtime_records", None) or [])
    return records


def forward_order_modules(module):
    return runtime_call_modules(module) or list(
        getattr(module, "children_ordered_module", None) or []
    )


def child_forward_index(parent_module, child_module, default=0):
    if parent_module is None:
        return default
    modules = getattr(parent_module, "children_ordered_module", None) or []
    if child_module not in modules:
        return default
    return modules.index(child_module)


def leaf_modules(module):
    children = module_children(module)
    if module.is_leaf_module or not children:
        return [module]
    leaves = []
    for child in children:
        if hasattr(child, "leaf_modules"):
            leaves.extend(leaf_modules(child))
        else:
            leaves.append(child)
    return leaves


def first_leaf(module):
    leaves = leaf_modules(module)
    return leaves[0] if leaves else module


def last_leaf(module):
    leaves = leaf_modules(module)
    return leaves[-1] if leaves else module


def first_called_module(module):
    modules = forward_order_modules(module)
    if not modules:
        raise RuntimeError(f"{module.__class__.__name__} has no recorded child calls")
    return modules[0]


def last_called_module(module):
    modules = forward_order_modules(module)
    if not modules:
        raise RuntimeError(f"{module.__class__.__name__} has no recorded child calls")
    return modules[-1]


def first_compute_module(module):
    modules = forward_order_modules(module)
    return modules[0] if modules else module


def _clear_prefill_layers(module, seen=None):
    if seen is None:
        seen = set()
    if module is None or id(module) in seen:
        return
    seen.add(id(module))
    module.simu_layers = []
    children = list(getattr(module, "children_ordered_module", None) or [])
    children.extend(
        record.module
        for record in getattr(module, "_runtime_records", []) or []
        if getattr(record, "kind", None) == "module"
        and getattr(record, "module", None) is not None
    )
    for child in children:
        _clear_prefill_layers(child, seen)


def snapshot_runtime_call(module):
    parent_module = module.parent_module
    module.parent_module = None
    try:
        snapshot = deepcopy(module)
    finally:
        module.parent_module = parent_module
    snapshot.parent_module = None
    _clear_prefill_layers(snapshot)
    return snapshot


def snapshot_runtime_records_for_module(module, called_module):
    records = getattr(module, "_runtime_records", None) or []
    for idx, record in enumerate(records):
        if getattr(record, "kind", None) == "module" and record.module is called_module:
            records[idx] = dataclass_replace(
                record,
                module=snapshot_runtime_call(called_module),
            )


def tensor_modeling_coverage_records(module):
    records = []
    children = module_children(module)
    if children:
        for child in children:
            if hasattr(child, "get_tensor_modeling_coverage_records"):
                records.extend(tensor_modeling_coverage_records(child))
        return records
    if module.is_leaf_module:
        records.append(
            {
                "module": module.full_name or module.name or module.__class__.__name__,
                "class": module.__class__.__name__,
                "activation": bool(
                    getattr(module, "_tensor_modeling_activation_ready", False)
                ),
                "compute": bool(
                    getattr(module, "_tensor_modeling_compute_ready", False)
                ),
                "activation_contract": getattr(
                    module,
                    "_tensor_modeling_activation_contract",
                    None,
                ),
                "compute_contract": getattr(
                    module,
                    "_tensor_modeling_compute_contract",
                    None,
                ),
            }
        )
    return records


def tensor_modeling_coverage_summary(module):
    records = tensor_modeling_coverage_records(module)
    total = len(records)
    activation = sum(1 for record in records if record["activation"])
    compute = sum(1 for record in records if record["compute"])
    full = sum(1 for record in records if record["activation"] and record["compute"])
    return {
        "total": total,
        "activation": activation,
        "compute": compute,
        "full": full,
        "records": records,
        "missing": [
            record
            for record in records
            if not (record["activation"] and record["compute"])
        ],
    }
