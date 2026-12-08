import json
from pathlib import Path

import pytest

from midi_codecs.hf_tokenizer import (
    build_hf_tokenizer,
    occupied_vocab_size,
    load_tokenizer_and_codec,
    save_tokenizer_and_codec,
)
from midi_codecs.dyadic_time_codec import DyadicTimeCodec


def test_build_hf_tokenizer_pads_to_vocab_size() -> None:
    codec = DyadicTimeCodec()
    tokenizer = build_hf_tokenizer(codec, vocab_size=512)

    assert len(tokenizer) == 512
    assert tokenizer.pad_token_id == 0
    occupied = occupied_vocab_size(codec)
    assert occupied < 512
    assert tokenizer.convert_tokens_to_ids("<PLACEHOLDER_0>") == occupied
    assert tokenizer.convert_tokens_to_ids("<PLACEHOLDER_1>") == occupied + 1


def test_build_hf_tokenizer_rejects_vocab_size_below_occupied() -> None:
    codec = DyadicTimeCodec()
    with pytest.raises(ValueError, match="smaller than the occupied vocabulary"):
        build_hf_tokenizer(codec, vocab_size=occupied_vocab_size(codec) - 1)


def test_save_tokenizer_config_uses_pretrained_tokenizer_fast(tmp_path: Path) -> None:
    codec = DyadicTimeCodec()
    tokenizer = build_hf_tokenizer(codec, vocab_size=512)
    note_on = tokenizer.convert_tokens_to_ids("NOTE_ON_60")

    save_tokenizer_and_codec(tmp_path, tokenizer=tokenizer, codec=codec)

    config = json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert config["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert "backend" not in config
    loaded, loaded_codec = load_tokenizer_and_codec(tmp_path)
    assert loaded.convert_tokens_to_ids("NOTE_ON_60") == note_on
    assert loaded.eos_token_id == tokenizer.eos_token_id
    assert loaded_codec.to_dict() == codec.to_dict()
