"""Hook helpers for forward-driven module registration."""

from simumax.core import module_registry
from simumax.core import module_tree


def _assert_init_ready(module, action):
    assert module.init_ready, (
        f"Module {module.__class__.__name__} must be initialized before {action}"
    )


def _add_hook(module, attr_name, hook):
    hooks = getattr(module, attr_name, None)
    if hooks is None:
        hooks = []
        setattr(module, attr_name, hooks)
    hooks.append(hook)
    return module


def add_ordered_module_hook(module, hook):
    return _add_hook(module, "ordered_module_hooks", hook)


def add_forward_pre_hook(module, hook):
    return _add_hook(module, "forward_pre_hooks", hook)


def add_forward_post_hook(module, hook):
    return _add_hook(module, "forward_post_hooks", hook)


def _call_hooks(module, attr_name, *args):
    hooks = getattr(module, attr_name, None)
    if hooks is not None:
        for hook in hooks:
            hook(module, *args)


def call_ordered_module_hooks(module, *args):
    return _call_hooks(module, "ordered_module_hooks", *args)


def call_forward_pre_hooks(module, *args):
    return _call_hooks(module, "forward_pre_hooks", *args)


def call_forward_post_hooks(module, *args):
    return _call_hooks(module, "forward_post_hooks", *args)


def register_add_ordered_module_hooks(module, hook):
    _assert_init_ready(module, "registering hooks")
    add_ordered_module_hook(module, hook)
    for child in module_tree.known_child_modules(module):
        child.register_add_ordered_module_hooks(hook)
    return module


def register_add_forward_pre_hook(module, hook):
    _assert_init_ready(module, "registering hooks")
    add_forward_pre_hook(module, hook)
    for child in module_tree.known_child_modules(module):
        child.register_add_forward_pre_hook(hook)
    return module


def register_forward_post_hook(module, hook):
    _assert_init_ready(module, "registering hooks")
    add_forward_post_hook(module, hook)
    for child in module_tree.known_child_modules(module):
        child.register_forward_post_hook(hook)
    return module


def register_module(module, name_or_module, child_module, module_cls):
    if child_module is not None or isinstance(name_or_module, str):
        return module_registry.add_module(
            module,
            name_or_module,
            child_module,
            module_cls,
        )
    sub_module = name_or_module
    module.children_ordered_module.append(sub_module)
    call_ordered_module_hooks(module, sub_module)
    return sub_module
