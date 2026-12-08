# midi-codecs

MIDI codecs, HuggingFace WordLevel tokenizer helpers, and fortepyan-based MIDI I/O for shipping piano language models.

Install this package next to a checkpoint that contains `tokenizer.json`, `midi_codec.json`, and model weights. It turns MIDI files into the token ids the model expects, and turns generated ids back into MIDI.

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

## Install

From GitHub:

```bash
pip install "git+https://github.com/WojciechMat/midi-codecs.git"
```

Or clone and develop locally:

```bash
uv sync
```

## Encode and decode

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from midi_codecs import FortepyanPreprocessor, encode_notes, load_codec, notes_to_midi

repo_id = "wmatejuk/midi-gpt-38M"  # or a local checkpoint directory
model = AutoModelForCausalLM.from_pretrained(repo_id)
tokenizer = AutoTokenizer.from_pretrained(repo_id)
codec = load_codec(repo_id)

notes = FortepyanPreprocessor()(Path("prompt.mid").read_bytes())
prompt_ids = encode_notes(notes, codec=codec, tokenizer=tokenizer)
output = model.generate(
    torch.tensor([prompt_ids]),
    max_new_tokens=256,
    eos_token_id=tokenizer.eos_token_id,
)
generated_ids = output[0].tolist()

out_notes = codec.untokenize(
    tokenizer.convert_ids_to_tokens(generated_ids),
    complete_notes=True,
)
Path("out.mid").write_bytes(notes_to_midi(out_notes))
```

For a Hub subfolder, pass the same `subfolder=` to the model, tokenizer, and `load_codec`.

Shipped checkpoints typically pin the dyadic codec via `midi_codec.json`, for example:

```json
{"name": "dyadic", "config": {"time_unit": 0.01, "n_velocity_bins": 32, "max_time_step": 1.0}}
```

## MIDI preprocessing

`FortepyanPreprocessor` matches the training note tables (`*-sustain-v2`):

- Merges tracks and converts ticks to seconds.
- Extends note ends with the sustain pedal (CC64; fortepyan threshold 62).
- Keeps pitches in 21–108 (88 piano keys). The dyadic codec has no tokens outside that range.

## Public API

| Symbol | Role |
| --- | --- |
| `build_codec` / `codec_from_dict` | Construct a codec by name or from `midi_codec.json` |
| `build_hf_tokenizer` / `save_tokenizer_and_codec` / `load_tokenizer_and_codec` / `load_codec` | WordLevel HF tokenizer + codec sidecar |
| `encode_notes` | Notes DataFrame → token ids |
| `FortepyanPreprocessor` | MIDI bytes → notes DataFrame |
| `notes_to_midi` | Notes DataFrame → MIDI bytes |

Registered codecs: `dyadic`, `beat`, `one_time`, `oore`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check --fix .
uv run ruff format .
uv run ty check
```

Install [pre-commit](https://pre-commit.com/) once, then:

```bash
pre-commit install
```
