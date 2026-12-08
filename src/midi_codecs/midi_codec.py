"""Base class for MIDI codecs.

A codec converts musical data (a notes DataFrame) into a sequence of token
strings and back. Codecs deliberately have no token-to-id mapping: ids,
padding, and special tokens are handled by a HuggingFace WordLevel tokenizer
built from the codec vocabulary (see ``midi_codecs.hf_tokenizer``).
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd


class MidiCodec(ABC):
    """Converts note DataFrames to musical token strings and back.

    Attributes:
        name: Registry name of the codec, used in serialized configs.
        config: Constructor parameters, sufficient to rebuild the codec.
    """

    name: ClassVar[str]

    def __init__(self, config: dict[str, Any]):
        self.config = dict(config)

    @property
    @abstractmethod
    def vocab(self) -> list[str]:
        """All musical tokens this codec can emit, in a stable order.

        Contains no special tokens (padding, BOS/EOS, placeholders); those are
        owned by the HuggingFace tokenizer layer.
        """

    @abstractmethod
    def tokenize(self, notes_df: pd.DataFrame) -> list[str]:
        """Encode notes as a sequence of token strings.

        Args:
            notes_df: DataFrame with columns [start, end, pitch, velocity].

        Returns:
            Token strings drawn from :attr:`vocab`.
        """

    @abstractmethod
    def untokenize(self, tokens: list[str]) -> pd.DataFrame:
        """Decode token strings back into a notes DataFrame.

        Tokens outside the codec vocabulary (e.g. special tokens produced by
        the model) are ignored.

        Args:
            tokens: The list of tokens to decode.

        Returns:
            DataFrame with columns [start, end, pitch, velocity].
        """

    def to_dict(self) -> dict[str, Any]:
        """Serializable description: codec name plus its configuration."""
        return {"name": self.name, "config": self.config}
