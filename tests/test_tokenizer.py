import json
from pathlib import Path

import pytest

from midi_codecs.hf_tokenizer import (
    load_codec,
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


def test_load_codec_reads_hub_repo_via_hf_hub_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codec = DyadicTimeCodec(time_unit=0.02, n_velocity_bins=16)
    payload = tmp_path / "midi_codec.json"
    payload.write_text(json.dumps(codec.to_dict()), encoding="utf-8")
    seen: dict[str, object] = {}

    def fake_download(*, repo_id: str, filename: str, subfolder: str | None = None, repo_type: str = "model") -> str:
        seen.update(repo_id=repo_id, filename=filename, subfolder=subfolder, repo_type=repo_type)
        return str(payload)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    loaded = load_codec("org/model-name", subfolder="run-a")

    assert loaded.to_dict() == codec.to_dict()
    assert seen == {
        "repo_id": "org/model-name",
        "filename": "midi_codec.json",
        "subfolder": "run-a",
        "repo_type": "model",
    }


def test_load_codec_reads_local_subfolder(tmp_path: Path) -> None:
    codec = DyadicTimeCodec()
    nested = tmp_path / "C1e17-d256-6.45M"
    nested.mkdir()
    (nested / "midi_codec.json").write_text(json.dumps(codec.to_dict()), encoding="utf-8")

    loaded = load_codec(tmp_path, subfolder="C1e17-d256-6.45M")

    assert loaded.to_dict() == codec.to_dict()
