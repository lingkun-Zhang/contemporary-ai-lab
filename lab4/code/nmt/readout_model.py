"""Original (B) and scaled (S) attention with identical parameters."""
from .gru import GRUSeq2Seq


class Readout(GRUSeq2Seq):
    def __init__(self, variant, dropout=.3):
        if variant not in ("B", "S"):
            raise ValueError(variant)
        super().__init__("B", dropout=dropout)
        self.variant = variant
        self.width = 448
        self.multiplier = self.width**-.5 if variant == "S" else 1.

    def read_inputs(self, query, memory):
        """Key/value and both query streams are unprojected in these two models."""
        return query, memory, memory, query
