"""Config loading. Duplicate keys are an error: plain YAML silently keeps the last one,
which once left an old `cursor:` section overriding the real one."""
import yaml


class _StrictLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    seen = {}
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None,
                f"duplicate key '{key}' (line {key_node.start_mark.line + 1}, "
                f"first at line {seen[key] + 1}): only one is used, remove the other",
                key_node.start_mark)
        seen[key] = key_node.start_mark.line
    return loader.construct_mapping(node, deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_StrictLoader)
