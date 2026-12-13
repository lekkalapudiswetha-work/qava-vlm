"""External Transformers/Quanto comparator and packed tensor accounting."""

from collections import Counter

from transformers.cache_utils import QuantizedCache

COMPONENTS = {"_data": "payload", "_scale": "scale", "_shift": "shift"}


def make_quanto(model_config, bits: int, group_size: int, residual: int):
    return QuantizedCache(
        "quanto",
        model_config,
        nbits=bits,
        axis_key=0,
        axis_value=0,
        q_group_size=group_size,
        residual_length=residual,
    )


def quanto_storage(cache: QuantizedCache) -> dict[str, int]:
    sizes = Counter()
    seen = set()

    def count(tensor, component):
        if tensor is None:
            return
        flatten = getattr(tensor, "__tensor_flatten__", None)
        if flatten:
            children, _ = flatten()
            for name in children:
                count(getattr(tensor, name), COMPONENTS[name])
            return
        storage = tensor.untyped_storage()
        if storage.nbytes() and storage._cdata not in seen:
            seen.add(storage._cdata)
            sizes[component] += storage.nbytes()

    for layer in cache.layers:
        count(layer.keys, "residual")
        count(layer.values, "residual")
        count(layer._quantized_keys, "payload")
        count(layer._quantized_values, "payload")
    return dict(sizes)
