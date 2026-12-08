"""Codec registry: build codecs by name or from a serialized description."""

from typing import Any

from midi_codecs.beat_codec import BeatCodec
from midi_codecs.midi_codec import MidiCodec
from midi_codecs.oore_codec import OoreCodec
from midi_codecs.one_time_codec import OneTimeCodec
from midi_codecs.dyadic_time_codec import DyadicTimeCodec

CODECS: dict[str, type[MidiCodec]] = {
    codec_class.name: codec_class for codec_class in (DyadicTimeCodec, BeatCodec, OneTimeCodec, OoreCodec)
}


def build_codec(name: str, config: dict[str, Any] | None = None) -> MidiCodec:
    """Instantiate a codec by registry name.

    Args:
        name: One of ``dyadic``, ``beat``, ``one_time``, ``oore``.
        config: Constructor keyword arguments; codec defaults when omitted.

    Raises:
        ValueError: If ``name`` is not a registered codec.
    """
    if name not in CODECS:
        known = ", ".join(sorted(CODECS))
        raise ValueError(f"Unknown codec {name!r}; expected one of: {known}.")
    return CODECS[name](**(config or {}))


def codec_from_dict(payload: dict[str, Any]) -> MidiCodec:
    """Rebuild a codec from its ``to_dict()`` description."""
    return build_codec(payload["name"], payload.get("config"))
