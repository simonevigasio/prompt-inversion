"""Victim-model setup of Cola DLM: only the released checkpoint for now.

Same fields as ELF's and DiffuSeq's BackboneSetup, so a pipeline config's ``backbone:``
section reads the same for every family. Random weights and a Cola without its 16-dim
latent bottleneck are not implemented: no experiment uses them yet.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class BackboneSetup:
    weights: Literal["checkpoint", "random"] = "checkpoint"
    bottleneck: bool = True
    init: Literal["upstream", "normal"] = "upstream"
    init_std: float = 0.02
    init_seed: int = 0

    def __post_init__(self):
        if self.weights != "checkpoint" or self.bottleneck is not True or self.init != "upstream":
            raise ValueError("Cola DLM supports only the released checkpoint (weights: checkpoint, "
                             "bottleneck: true, init: upstream)")
        if type(self.init_std) not in (int, float) or self.init_std <= 0:
            raise ValueError("init_std must be a positive number")
        if type(self.init_seed) is not int:
            raise ValueError("init_seed must be int")
