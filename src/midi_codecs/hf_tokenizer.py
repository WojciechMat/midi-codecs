"""HuggingFace tokenizer layer on top of MIDI codecs.

The codec turns notes into token strings; this module owns everything about
ids. It builds a WordLevel ``PreTrainedTokenizerFast`` whose vocabulary is
the codec vocabulary plus special tokens and placeholder slots, and it saves
and loads the tokenizer together with the codec configuration that produced
the token sequences (``midi_codec.json``).

Vocabulary layout::

    <PAD> <UNK> <BOS> <EOS> | codec.vocab ... | <PLACEHOLDER_0> ...

Placeholders reserve id space so special tokens can be introduced later
without changing the model's embedding size.
"""

import json
from typing import Any
from pathlib import Path

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from midi_codecs.registry import codec_from_dict
from midi_codecs.midi_codec import MidiCodec

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

CODEC_CONFIG_FILENAME = "midi_codec.json"


def placeholder_token(index: int) -> str:
    return f"<PLACEHOLDER_{index}>"


def occupied_vocab_size(codec: MidiCodec) -> int:
    """Number of ids taken by special tokens plus the codec vocabulary."""
    return len(SPECIAL_TOKENS) + len(codec.vocab)


def n_placeholders_for_vocab_size(codec: MidiCodec, vocab_size: int) -> int:
    """How many placeholder tokens are needed to reach ``vocab_size``.

    Args:
        codec: MIDI codec providing the musical token vocabulary.
        vocab_size: Target tokenizer and model vocabulary size.

    Returns:
        Non-negative placeholder count.

    Raises:
        ValueError: If ``vocab_size`` is smaller than specials plus codec tokens.
    """
    occupied = occupied_vocab_size(codec)
    if vocab_size < occupied:
        raise ValueError(
            f"vocab_size={vocab_size} is smaller than the occupied vocabulary "
            f"({occupied}: {len(SPECIAL_TOKENS)} special tokens + {len(codec.vocab)} "
            f"{codec.name} codec tokens). Increase data.vocab_size."
        )
    return vocab_size - occupied


def build_hf_tokenizer(
    codec: MidiCodec,
    *,
    vocab_size: int | None = None,
    n_placeholder_tokens: int | None = None,
    model_max_length: int | None = None,
) -> PreTrainedTokenizerFast:
    """Build a WordLevel HuggingFace tokenizer over the codec vocabulary.

    The result is a standard ``PreTrainedTokenizerFast``: it supports
    ``convert_tokens_to_ids`` / ``convert_ids_to_tokens``, padding and
    truncation via ``__call__``, ``save_pretrained`` / ``from_pretrained``,
    and exposes ``pad_token_id`` / ``bos_token_id`` / ``eos_token_id`` for
    models and collators.

    Pass ``vocab_size`` to pad with placeholders until the tokenizer (and the
    model's embedding table) has that many ids. Alternatively pass
    ``n_placeholder_tokens`` for an explicit placeholder count.

    Args:
        codec: MIDI codec providing the musical token vocabulary.

    Keyword Args:
        vocab_size: Target total vocabulary size. Placeholders fill the remainder
            after special tokens and codec tokens.
        n_placeholder_tokens: Explicit placeholder count. Mutually exclusive
            with ``vocab_size``. Defaults to 0 if neither is set.
        model_max_length: Optional context length recorded on the tokenizer.

    Raises:
        ValueError: If the codec vocabulary collides with the special tokens,
            if both size arguments are set, or if ``vocab_size`` is too small.
    """
    if vocab_size is not None and n_placeholder_tokens is not None:
        raise ValueError("Specify only one of vocab_size or n_placeholder_tokens.")
    if vocab_size is not None:
        n_placeholder_tokens = n_placeholders_for_vocab_size(codec, vocab_size)
    elif n_placeholder_tokens is None:
        n_placeholder_tokens = 0

    music_tokens = codec.vocab
    collisions = set(SPECIAL_TOKENS) & set(music_tokens)
    if collisions:
        raise ValueError(f"Codec vocabulary collides with special tokens: {sorted(collisions)}")

    placeholders = [placeholder_token(index) for index in range(n_placeholder_tokens)]
    vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS + music_tokens + placeholders)}
    if len(vocab) != len(SPECIAL_TOKENS) + len(music_tokens) + len(placeholders):
        raise ValueError("Codec vocabulary contains duplicate tokens.")

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token=UNK_TOKEN))
    backend.pre_tokenizer = WhitespaceSplit()

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        model_max_length=model_max_length,
    )


def save_tokenizer_and_codec(
    directory: str | Path,
    *,
    tokenizer: PreTrainedTokenizerFast,
    codec: MidiCodec,
) -> None:
    """Write HuggingFace tokenizer files plus the codec description.

    The directory afterwards contains ``tokenizer.json`` (and friends),
    loadable with ``PreTrainedTokenizerFast.from_pretrained`` and with
    ``AutoTokenizer``, and ``midi_codec.json`` describing how notes were
    turned into tokens. This project pins transformers below 5, the same
    range vLLM loads, so ``save_pretrained`` writes ``PreTrainedTokenizerFast``
    rather than ``TokenizersBackend``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(directory)
    with (directory / CODEC_CONFIG_FILENAME).open("w", encoding="utf-8") as file:
        json.dump(codec.to_dict(), file, indent=2)


def encode_notes(
    notes_df: Any,
    *,
    codec: MidiCodec,
    tokenizer: PreTrainedTokenizerFast,
) -> list[int]:
    """Notes DataFrame -> codec token strings -> tokenizer ids."""

    ids = tokenizer.convert_tokens_to_ids(codec.tokenize(notes_df))
    return ids if isinstance(ids, list) else [ids]


def load_codec(source: str | Path, *, subfolder: str | None = None) -> MidiCodec:
    """Rebuild the codec from ``midi_codec.json``.

    ``source`` may be a local directory or a Hugging Face Hub model id. When
    ``source`` exists on disk it is read locally; otherwise it is treated as a
    Hub repo id and ``midi_codec.json`` is downloaded (optionally from
    ``subfolder``).
    """
    path = _codec_config_path(source, subfolder=subfolder)
    with Path(path).open("r", encoding="utf-8") as file:
        return codec_from_dict(json.load(file))


def load_tokenizer_and_codec(
    source: str | Path,
    *,
    subfolder: str | None = None,
) -> tuple[PreTrainedTokenizerFast, MidiCodec]:
    """Load the HuggingFace tokenizer and codec saved by ``save_tokenizer_and_codec``.

    ``source`` may be a local directory or a Hugging Face Hub model id, matching
    ``PreTrainedTokenizerFast.from_pretrained``. Pass ``subfolder`` when the
    export lives under a Hub subfolder.
    """
    if subfolder is None:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(source)
    else:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(source, subfolder=subfolder)
    return tokenizer, load_codec(source, subfolder=subfolder)


def _codec_config_path(source: str | Path, *, subfolder: str | None = None) -> str:
    """Return a filesystem path to ``midi_codec.json`` for ``source``."""
    local = Path(source)
    if local.exists():
        if subfolder is not None:
            local = local / subfolder
        path = local / CODEC_CONFIG_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"No {CODEC_CONFIG_FILENAME} in {local}.")
        return str(path)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError("Install huggingface_hub to load codecs from the Hugging Face Hub.") from error

    return hf_hub_download(
        repo_id=str(source),
        filename=CODEC_CONFIG_FILENAME,
        subfolder=subfolder,
        repo_type="model",
    )
