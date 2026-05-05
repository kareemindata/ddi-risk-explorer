from .label_map import LABEL_MAP, get_label_text

__all__ = [
    "LABEL_MAP",
    "get_label_text",
    "load_drugbank_ddi",
    "load_twosides",
]


def load_drugbank_ddi(*args, **kwargs):
    from .loaders import load_drugbank_ddi as _load
    return _load(*args, **kwargs)


def load_twosides(*args, **kwargs):
    from .twosides_loader import load_twosides as _load
    return _load(*args, **kwargs)

