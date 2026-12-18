"""Small torch.nn-like containers for forward-driven SimuMax modules."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, MutableMapping, MutableSequence

from simumax.core import module_registry
from simumax.core.module_base import MetaModule
from simumax.core.tensor import Parameter


Module = MetaModule


def _is_module_container(value):
    return hasattr(value, "simumax_named_modules")


def _check_module_like(module):
    if isinstance(module, MetaModule) or _is_module_container(module):
        return module
    raise TypeError(
        f"simumax.nn containers expect MetaModule instances, got {type(module).__name__}"
    )


def _check_parameter_like(parameter):
    if parameter is None or getattr(parameter, "_is_simumax_parameter", False):
        return parameter
    raise TypeError(
        "simumax.nn parameter containers expect Parameter instances, "
        f"got {type(parameter).__name__}"
    )


def _iter_named_modules(prefix, value):
    if isinstance(value, MetaModule):
        yield prefix, value
        return
    named_modules = getattr(value, "simumax_named_modules", None)
    if named_modules is None:
        return
    for name, module in named_modules():
        full_name = f"{prefix}.{name}" if prefix and name else prefix or name
        yield full_name, module


class _ContainerRegistrationMixin:
    """Shared parent-registration glue for torch-like module containers."""

    def _simumax_init_registration(self):
        self._simumax_parent = None
        self._simumax_parent_prefix = None

    def _simumax_bind_parent(self, parent, prefix):
        self._simumax_parent = parent
        self._simumax_parent_prefix = str(prefix)
        self._simumax_register_all()
        return self

    def _simumax_unbind_parent(self):
        self._simumax_clear_registered_members()
        self._simumax_parent = None
        self._simumax_parent_prefix = None
        return self

    def _simumax_full_name(self, name):
        prefix = self._simumax_parent_prefix
        return f"{prefix}.{name}" if prefix and name else prefix or name

    def _simumax_name_owned_by_this_container(self, name):
        prefix = self._simumax_parent_prefix
        return bool(
            isinstance(name, str)
            and prefix
            and (name == prefix or name.startswith(f"{prefix}."))
        )

    def _simumax_clear_registered_members(self):
        parent = self._simumax_parent
        if parent is None:
            return
        module_registry.unregister_child_modules_matching(
            parent,
            self._simumax_name_owned_by_this_container,
            MetaModule,
        )

    def _simumax_register_member(self, name, module):
        parent = self._simumax_parent
        if parent is None:
            return
        bind_parent = getattr(module, "_simumax_bind_parent", None)
        if bind_parent is not None and not isinstance(module, MetaModule):
            bind_parent(parent, self._simumax_full_name(str(name)))
            return
        for child_name, child in _iter_named_modules(str(name), module):
            full_name = self._simumax_full_name(child_name)
            module_registry.register_container_child_module(
                parent,
                full_name,
                child,
                MetaModule,
                rename_existing=self._simumax_name_owned_by_this_container,
            )

    def _simumax_register_all(self):
        parent = self._simumax_parent
        if parent is None:
            return
        self._simumax_clear_registered_members()
        for name, module in self.named_children():
            self._simumax_register_member(name, module)
        module_registry.refresh_child_module_leaf_status(parent)


class ModuleList(_ContainerRegistrationMixin, MutableSequence):
    """List container matching the parts of ``torch.nn.ModuleList`` SimuMax needs."""

    def __init__(self, modules=None):
        self._modules = []
        self._simumax_init_registration()
        if modules is not None:
            self.extend(modules)

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return ModuleList(self._modules[idx])
        return self._modules[idx]

    def __setitem__(self, idx, module):
        if isinstance(idx, slice):
            self._modules[idx] = [_check_module_like(item) for item in module]
            self._simumax_register_all()
            return
        self._modules[idx] = _check_module_like(module)
        self._simumax_register_all()

    def __delitem__(self, idx):
        del self._modules[idx]
        self._simumax_register_all()

    def insert(self, idx, module):
        self._modules.insert(idx, _check_module_like(module))
        self._simumax_register_all()

    def append(self, module):
        module = _check_module_like(module)
        self._modules.append(module)
        self._simumax_register_member(str(len(self._modules) - 1), module)
        return self

    def extend(self, modules):
        if not isinstance(modules, Iterable):
            raise TypeError("ModuleList.extend expects an iterable")
        for module in modules:
            self.append(module)
        return self

    def __iadd__(self, modules):
        return self.extend(modules)

    def children(self):
        return iter(self._modules)

    def named_children(self):
        for idx, module in enumerate(self._modules):
            yield str(idx), module

    def simumax_named_modules(self):
        for idx, module in enumerate(self._modules):
            yield from _iter_named_modules(str(idx), module)

    def __repr__(self):
        body = ", ".join(repr(module) for module in self._modules)
        return f"{self.__class__.__name__}([{body}])"


class Sequential(ModuleList):
    """Sequentially call contained modules, like ``torch.nn.Sequential``."""

    def __init__(self, *modules):
        super().__init__()
        self._names = []
        if len(modules) == 1 and hasattr(modules[0], "items"):
            for name, module in modules[0].items():
                self._names.append(str(name))
                self._modules.append(_check_module_like(module))
            return
        for idx, module in enumerate(modules):
            self._names.append(str(idx))
            self._modules.append(_check_module_like(module))

    def append(self, module):
        module = _check_module_like(module)
        self._names.append(str(len(self._modules)))
        self._modules.append(module)
        self._simumax_register_member(self._names[-1], module)
        return self

    def insert(self, idx, module):
        self._modules.insert(idx, _check_module_like(module))
        self._names = [str(i) for i in range(len(self._modules))]
        self._simumax_register_all()

    def __setitem__(self, idx, module):
        if isinstance(idx, slice):
            self._modules[idx] = [_check_module_like(item) for item in module]
            self._names = [str(i) for i in range(len(self._modules))]
        else:
            self._modules[idx] = _check_module_like(module)
        self._simumax_register_all()

    def __delitem__(self, idx):
        del self._modules[idx]
        self._names = [str(i) for i in range(len(self._modules))]
        self._simumax_register_all()

    def named_children(self):
        for name, module in zip(self._names, self._modules):
            yield name, module

    def simumax_named_modules(self):
        for name, module in self.named_children():
            yield from _iter_named_modules(name, module)

    def forward(self, input, *args, **kwargs):
        output = input
        for idx, module in enumerate(self._modules):
            if idx == 0:
                output = module(output, *args, **kwargs)
            else:
                output = module(output)
        return output

    __call__ = forward


class ModuleDict(_ContainerRegistrationMixin, MutableMapping):
    """Dict container matching the parts of ``torch.nn.ModuleDict`` SimuMax needs."""

    def __init__(self, modules=None):
        self._modules = OrderedDict()
        self._simumax_init_registration()
        if modules is not None:
            self.update(modules)

    def __getitem__(self, key):
        return self._modules[key]

    def __setitem__(self, key, module):
        key = str(key)
        module = _check_module_like(module)
        self._modules[key] = module
        self._simumax_register_all()

    def __delitem__(self, key):
        del self._modules[key]
        self._simumax_register_all()

    def __iter__(self):
        return iter(self._modules)

    def __len__(self):
        return len(self._modules)

    def children(self):
        return iter(self._modules.values())

    def named_children(self):
        return iter(self._modules.items())

    def simumax_named_modules(self):
        for name, module in self._modules.items():
            yield from _iter_named_modules(name, module)

    def __repr__(self):
        body = ", ".join(f"{key}: {value!r}" for key, value in self._modules.items())
        return f"{self.__class__.__name__}({{{body}}})"


class _ParameterContainerMixin:
    """Shared registration glue for torch-like parameter containers."""

    def _simumax_init_parameter_registration(self):
        self._simumax_parent = None
        self._simumax_parent_prefix = None

    def _simumax_bind_parent(self, parent, prefix):
        self._simumax_parent = parent
        self._simumax_parent_prefix = str(prefix)
        self._simumax_register_all()
        return self

    def _simumax_unbind_parent(self):
        self._simumax_clear_registered_parameters()
        self._simumax_parent = None
        self._simumax_parent_prefix = None
        return self

    def _simumax_full_name(self, name):
        prefix = self._simumax_parent_prefix
        return f"{prefix}.{name}" if prefix and name else prefix or name

    def _simumax_name_owned_by_this_container(self, name):
        prefix = self._simumax_parent_prefix
        return bool(
            isinstance(name, str)
            and prefix
            and (name == prefix or name.startswith(f"{prefix}."))
        )

    def _simumax_clear_registered_parameters(self):
        parent = self._simumax_parent
        if parent is None:
            return
        parameters = getattr(parent, "_parameters", None)
        if parameters is None:
            return
        for name in list(parameters):
            if self._simumax_name_owned_by_this_container(name):
                parameters.pop(name, None)

    def _simumax_register_all(self):
        parent = self._simumax_parent
        if parent is None:
            return
        self._simumax_clear_registered_parameters()
        for name, parameter in self.named_parameters():
            if parameter is None:
                continue
            parent._parameters[self._simumax_full_name(name)] = parameter


class ParameterList(_ParameterContainerMixin, MutableSequence):
    """List container matching the parameter-registration parts of torch."""

    def __init__(self, parameters=None):
        self._parameters = []
        self._simumax_init_parameter_registration()
        if parameters is not None:
            self.extend(parameters)

    def __len__(self):
        return len(self._parameters)

    def __iter__(self):
        return iter(self._parameters)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return ParameterList(self._parameters[idx])
        return self._parameters[idx]

    def __setitem__(self, idx, parameter):
        if isinstance(idx, slice):
            self._parameters[idx] = [_check_parameter_like(item) for item in parameter]
        else:
            self._parameters[idx] = _check_parameter_like(parameter)
        self._simumax_register_all()

    def __delitem__(self, idx):
        del self._parameters[idx]
        self._simumax_register_all()

    def insert(self, idx, parameter):
        self._parameters.insert(idx, _check_parameter_like(parameter))
        self._simumax_register_all()

    def append(self, parameter):
        self._parameters.append(_check_parameter_like(parameter))
        self._simumax_register_all()
        return self

    def extend(self, parameters):
        if not isinstance(parameters, Iterable):
            raise TypeError("ParameterList.extend expects an iterable")
        for parameter in parameters:
            self.append(parameter)
        return self

    def __iadd__(self, parameters):
        return self.extend(parameters)

    def named_parameters(self):
        for idx, parameter in enumerate(self._parameters):
            yield str(idx), parameter

    def __repr__(self):
        body = ", ".join(repr(parameter) for parameter in self._parameters)
        return f"{self.__class__.__name__}([{body}])"


class ParameterDict(_ParameterContainerMixin, MutableMapping):
    """Dict container matching the parameter-registration parts of torch."""

    def __init__(self, parameters=None):
        self._parameters = OrderedDict()
        self._simumax_init_parameter_registration()
        if parameters is not None:
            self.update(parameters)

    def __getitem__(self, key):
        return self._parameters[str(key)]

    def __setitem__(self, key, parameter):
        self._parameters[str(key)] = _check_parameter_like(parameter)
        self._simumax_register_all()

    def __delitem__(self, key):
        del self._parameters[str(key)]
        self._simumax_register_all()

    def __iter__(self):
        return iter(self._parameters)

    def __len__(self):
        return len(self._parameters)

    def named_parameters(self):
        return iter(self._parameters.items())

    def __repr__(self):
        body = ", ".join(f"{key}: {value!r}" for key, value in self._parameters.items())
        return f"{self.__class__.__name__}({{{body}}})"


class _IdentityModule(MetaModule):
    def __init__(self, strategy, system, specific_name="Identity"):
        super().__init__(strategy, system, specific_name=specific_name)
        self.enable_forward_runtime()

    def forward(self, input, *args, **kwargs):
        return input


class Identity:
    """Zero-cost ``torch.nn.Identity``-like module with lazy parent binding."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = dict(kwargs)
        self._simumax_parent = None
        self._simumax_parent_prefix = None
        self._module = None

    def _simumax_bind_parent(self, parent, prefix):
        self._simumax_unbind_parent()
        self._simumax_parent = parent
        self._simumax_parent_prefix = str(prefix)
        self._module = _IdentityModule(
            parent.strategy,
            parent.system,
            specific_name=self._simumax_parent_prefix or "Identity",
        )
        module_registry.register_container_child_module(
            parent,
            self._simumax_parent_prefix,
            self._module,
            MetaModule,
        )
        return self

    def _simumax_unbind_parent(self):
        parent = self._simumax_parent
        module = self._module
        if parent is not None and module is not None:
            module_registry.unregister_child_module(
                parent,
                module,
                self._simumax_parent_prefix,
                MetaModule,
            )
        self._simumax_parent = None
        self._simumax_parent_prefix = None
        self._module = None
        return self

    def simumax_named_modules(self):
        if self._module is not None:
            yield "", self._module

    def children(self):
        return iter([self._module] if self._module is not None else [])

    def named_children(self):
        if self._module is not None:
            yield "", self._module

    def forward(self, input, *args, **kwargs):
        if self._module is not None:
            return self._module(input, *args, **kwargs)
        return input

    __call__ = forward

    def __repr__(self):
        return f"{self.__class__.__name__}()"


__all__ = [
    "Identity",
    "Module",
    "ModuleDict",
    "ModuleList",
    "Parameter",
    "ParameterDict",
    "ParameterList",
    "Sequential",
]
