"""Torch-like module, parameter, and buffer registration helpers."""


def is_parameter_like(value):
    return bool(getattr(value, "_is_simumax_parameter", False))


def module_attr_value(module, name):
    if name == "layers" and "_user_layers" in module.__dict__:
        return module.__dict__["_user_layers"]
    return module.__dict__.get(name)


def is_module_child_attr_name(module_cls, name):
    return bool(
        name
        and not name.startswith("_")
        and name != "parent_module"
        and name not in module_cls._non_child_module_attrs
    )


def unregister_child_module(module, child, name, module_cls):
    if not isinstance(child, module_cls):
        return
    registered_name = module.children_modules_names.get(child)
    if registered_name is not None and registered_name != str(name):
        return
    module.children_modules_names.pop(child, None)
    if child in module.children_modules:
        module.children_modules.remove(child)
    if child.parent_module is module:
        child.parent_module = None
    module.is_leaf_module = not bool(module.children_modules)


def unregister_child_modules_matching(module, name_predicate, module_cls):
    """Unregister children whose registered names match ``name_predicate``."""

    kept = []
    removed = []
    for child in module.children_modules:
        if not isinstance(child, module_cls):
            kept.append(child)
            continue
        name = module.children_modules_names.get(child)
        if name_predicate(name):
            removed.append(child)
            continue
        kept.append(child)
    module.children_modules = kept
    for child in removed:
        module.children_modules_names.pop(child, None)
        if child.parent_module is module:
            child.parent_module = None
    module.is_leaf_module = not bool(module.children_modules)
    return removed


def refresh_child_module_leaf_status(module):
    module.is_leaf_module = not bool(module.children_modules)
    return module.is_leaf_module


def unbind_module_attr(module, name, value, module_cls):
    if "children_modules" not in module.__dict__:
        return
    unbind_parent = getattr(value, "_simumax_unbind_parent", None)
    if unbind_parent is not None:
        unbind_parent()
        return
    unregister_child_module(module, value, name, module_cls)


def set_attr(module, name, value, module_cls):
    parameters = module.__dict__.get("_parameters")
    if (
        parameters is not None
        and name
        and not name.startswith("_")
        and is_parameter_like(value)
    ):
        parameters[name] = value
        object.__setattr__(module, name, value)
        return
    if parameters is not None and name in parameters and value is None:
        parameters[name] = None
        object.__setattr__(module, name, value)
        return
    if is_module_child_attr_name(module_cls, name):
        old_value = module_attr_value(module, name)
        if old_value is not value:
            unbind_module_attr(module, name, old_value, module_cls)
    object.__setattr__(module, name, value)
    if (
        "children_modules" in module.__dict__
        and is_module_child_attr_name(module_cls, name)
        and isinstance(value, module_cls)
        and value not in module.children_modules
    ):
        register_child_module(module, name, value, module_cls)
    bind_parent = getattr(value, "_simumax_bind_parent", None)
    if (
        bind_parent is not None
        and is_module_child_attr_name(module_cls, name)
        and "children_modules" in module.__dict__
    ):
        bind_parent(module, name)


def del_attr(module, name, module_cls):
    if is_module_child_attr_name(module_cls, name):
        unbind_module_attr(module, name, module_attr_value(module, name), module_cls)
    object.__delattr__(module, name)


def iter_member_child_modules(name, member, module_cls):
    if isinstance(member, module_cls):
        yield name, member
        return
    named_modules = getattr(member, "simumax_named_modules", None)
    if named_modules is None:
        return
    for child_name, child in named_modules():
        if not isinstance(child, module_cls):
            continue
        full_name = f"{name}.{child_name}" if child_name else name
        yield full_name, child


def set_children_modules(module, module_cls):
    is_leaf = True
    for name, member in vars(module).items():
        if name == "_user_layers":
            name = "layers"
        for child_name, child in iter_member_child_modules(name, member, module_cls):
            is_leaf = False
            if child.parent_module is None:
                child.parent_module = module
            if child.parent_module is module and child not in module.children_modules:
                module.children_modules.append(child)
                module.children_modules_names[child] = child_name
    return is_leaf


def register_child_module(module, name, child, module_cls):
    if child is None:
        return None
    if not isinstance(child, module_cls):
        raise TypeError(
            f"{module.__class__.__name__}.add_module expected a MetaModule, "
            f"got {type(child).__name__}"
        )
    child.parent_module = module
    if child not in module.children_modules:
        module.children_modules.append(child)
    name = str(name)
    module.children_modules_names[child] = name
    child.name = name
    module.is_leaf_module = False
    return child


def register_container_child_module(
    module,
    name,
    child,
    module_cls,
    *,
    rename_existing=None,
):
    """Register a child owned by a torch-like container.

    Containers may rebuild their visible names after list or dict mutation.
    Keep the ownership rule centralized with the normal module registry while
    still preserving the existing "do not steal children from another parent"
    behavior.
    """

    if not isinstance(child, module_cls):
        return False
    if child.parent_module is None:
        child.parent_module = module
    if child.parent_module is not module:
        return False
    name = str(name)
    if child not in module.children_modules:
        register_child_module(module, name, child, module_cls)
        return True

    existing_name = module.children_modules_names.get(child)
    if rename_existing is not None and rename_existing(existing_name):
        module.children_modules_names[child] = name
        child.name = name
    module.is_leaf_module = False
    return True


def validate_registry_name(kind, name):
    if not isinstance(name, str):
        raise TypeError(f"{kind} name should be a string")
    if not name:
        raise KeyError(f"{kind} name cannot be empty")
    if "." in name:
        raise KeyError(f'{kind} name cannot contain "."')


def add_module(module, name, child, module_cls):
    validate_registry_name("module", name)
    if child is None:
        setattr(module, name, None)
        return module
    child = register_child_module(module, name, child, module_cls)
    setattr(module, name, child)
    return module


def children(module):
    return iter(module.children_modules)


def named_children(module):
    for child in module.children_modules:
        yield module.children_modules_names.get(child, child.name), child


def modules(module):
    return (child for _, child in module.named_modules())


def named_modules(module, memo=None, prefix="", remove_duplicate=True):
    if memo is None:
        memo = set()
    module_id = id(module)
    if module_id in memo and remove_duplicate:
        return
    memo.add(module_id)
    yield prefix, module
    for name, child in module.named_children():
        if child is None:
            continue
        submodule_prefix = f"{prefix}.{name}" if prefix else str(name)
        yield from child.named_modules(
            memo=memo,
            prefix=submodule_prefix,
            remove_duplicate=remove_duplicate,
        )


def register_buffer(module, name, tensor, persistent=True):
    validate_registry_name("buffer", name)
    module._buffers[name] = tensor
    setattr(module, name, tensor)
    return module


def register_parameter(module, name, parameter):
    validate_registry_name("parameter", name)
    if parameter is not None and not is_parameter_like(parameter):
        raise TypeError(
            f"{module.__class__.__name__}.register_parameter expected a "
            f"simumax.nn.Parameter or None, got {type(parameter).__name__}"
        )
    module._parameters[name] = parameter
    setattr(module, name, parameter)
    return module


def named_buffers(module, prefix="", recurse=True, remove_duplicate=True):
    memo = set()
    modules_to_visit = (
        module.named_modules(prefix=prefix) if recurse else [(prefix, module)]
    )
    for module_prefix, current_module in modules_to_visit:
        for name, buffer in getattr(current_module, "_buffers", {}).items():
            if remove_duplicate and id(buffer) in memo:
                continue
            memo.add(id(buffer))
            full_name = f"{module_prefix}.{name}" if module_prefix else name
            yield full_name, buffer


def buffers(module, recurse=True):
    return (buffer for _, buffer in module.named_buffers(recurse=recurse))


def named_parameters(module, prefix="", recurse=True, remove_duplicate=True):
    memo = set()
    modules_to_visit = (
        module.named_modules(prefix=prefix) if recurse else [(prefix, module)]
    )
    for module_prefix, current_module in modules_to_visit:
        for name, parameter in getattr(current_module, "_parameters", {}).items():
            if parameter is None:
                continue
            if remove_duplicate and id(parameter) in memo:
                continue
            memo.add(id(parameter))
            full_name = f"{module_prefix}.{name}" if module_prefix else name
            yield full_name, parameter


def parameters(module, recurse=True):
    return (
        parameter
        for _, parameter in module.named_parameters(recurse=recurse)
    )
