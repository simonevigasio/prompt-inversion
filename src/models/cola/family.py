"""Cola DLM as a model family of the attack (see elf_inversion.models)."""
from .adapter import ColaAdapter as Adapter, load_tokenizer
from .forward import ForwardMetadata
from .setup import BackboneSetup

OBSERVATION_OPTIONS = ()


def load_metadata(fields: dict) -> ForwardMetadata:
    return ForwardMetadata(**fields)
