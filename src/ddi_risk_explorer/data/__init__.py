from .label_map import LABEL_MAP, get_label_text

__all__ = ["load_drugbank_ddi", "LABEL_MAP", "get_label_text"]


def load_drugbank_ddi(*args, **kwargs):
    from .loaders import load_drugbank_ddi as _load
    return _load(*args, **kwargs)

