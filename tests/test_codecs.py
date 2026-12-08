"""Codecs turn notes into tokens and back without losing the music.

The round-trip tests are properties: ``hypothesis`` generates note lists and
checks that decoding the tokens gives back the same notes on the codec's time
grid, whatever the notes are. No test compares against a hand-written token
list, so changing the vocabulary only breaks a test when it breaks the music.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from midi_codecs.registry import CODECS, build_codec, codec_from_dict
from midi_codecs.beat_codec import BeatCodec
from midi_codecs.oore_codec import OoreCodec
from midi_codecs.one_time_codec import OneTimeCodec
from midi_codecs.dyadic_time_codec import DyadicTimeCodec

property_test = settings(max_examples=60, deadline=None, derandomize=True)

# Event codecs (NOTE_ON/NOTE_OFF plus time shifts), with a step range that keeps
# OneTimeCodec's one-token-per-millisecond sequences short.
EVENT_CODECS = {
    "dyadic": (DyadicTimeCodec, 300),
    "one_time": (OneTimeCodec, 1500),
    "oore": (OoreCodec, 300),
}

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "<PLACEHOLDER_0>", "<PLACEHOLDER_7>"]


@st.composite
def grid_notes(draw, *, max_step: int, one_velocity_per_pitch: bool = False) -> list[tuple[int, int, int, int]]:
    """Piano notes as ``(pitch, start_step, end_step, velocity)``, on an integer step grid.

    Notes of the same pitch never overlap (one note-off cannot end two notes),
    but they may touch, as the browser's note editor allows.
    """

    candidates = draw(
        st.lists(
            st.tuples(
                st.integers(21, 108),
                st.integers(0, max_step),
                st.integers(1, max_step // 4 + 1),
                st.integers(1, 127),
            ),
            min_size=1,
            max_size=12,
        )
    )
    pitch_velocity = {pitch: velocity for pitch, _, _, velocity in candidates}
    kept: list[tuple[int, int, int, int]] = []
    for pitch, start, duration, velocity in candidates:
        end = start + duration
        same_pitch = [(s, e) for p, s, e, _ in kept if p == pitch]
        if all(end <= s or start >= e for s, e in same_pitch):
            kept.append((pitch, start, end, pitch_velocity[pitch] if one_velocity_per_pitch else velocity))
    return kept


def _frame(notes: list[tuple[int, int, int, int]], time_unit: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"start": start * time_unit, "end": end * time_unit, "pitch": pitch, "velocity": velocity}
            for pitch, start, end, velocity in notes
        ],
        columns=["start", "end", "pitch", "velocity"],
    )


def _on_grid(decoded: pd.DataFrame, time_unit: float) -> list[tuple[int, int, int]]:
    return sorted(
        (int(row["pitch"]), round(float(row["start"]) / time_unit), round(float(row["end"]) / time_unit))
        for row in decoded.to_dict(orient="records")
    )


def _velocity_bin(codec: DyadicTimeCodec, velocity: float) -> int:
    return int(np.digitize(velocity, codec.velocity_bin_edges)) - 1


@pytest.mark.parametrize("name", EVENT_CODECS)
@given(data=st.data())
@property_test
def test_event_codecs_give_back_every_note_on_their_time_grid(name: str, data) -> None:
    codec_class, max_step = EVENT_CODECS[name]
    codec = codec_class()
    notes = data.draw(grid_notes(max_step=max_step))

    decoded = codec.untokenize(codec.tokenize(_frame(notes, codec.time_unit)))

    assert _on_grid(decoded, codec.time_unit) == sorted((p, s, e) for p, s, e, _ in notes)
    by_note = {
        (int(r["pitch"]), round(float(r["start"]) / codec.time_unit)): r["velocity"]
        for r in decoded.to_dict(orient="records")
    }
    for pitch, start, _end, velocity in notes:
        assert _velocity_bin(codec, by_note[(pitch, start)]) == _velocity_bin(codec, velocity)


@given(notes=grid_notes(max_step=64, one_velocity_per_pitch=True))
@property_test
def test_beat_codec_gives_back_every_note_on_its_beat_grid(notes) -> None:
    codec = BeatCodec()

    decoded = codec.untokenize(codec.tokenize(_frame(notes, codec.time_unit)))

    assert _on_grid(decoded, codec.time_unit) == sorted((p, s, e) for p, s, e, _ in notes)
    velocities = {
        (int(r["pitch"]), round(float(r["start"]) / codec.time_unit)): int(r["velocity"])
        for r in decoded.to_dict(orient="records")
    }
    assert velocities == {(pitch, start): velocity for pitch, start, _end, velocity in notes}


@pytest.mark.parametrize("name", sorted(CODECS))
@given(notes=grid_notes(max_step=200))
@property_test
def test_every_token_a_codec_writes_is_in_its_vocabulary(name: str, notes) -> None:
    codec = build_codec(name)

    tokens = codec.tokenize(_frame(notes, 0.01))

    assert tokens
    assert set(tokens) <= set(codec.vocab)


@pytest.mark.parametrize("name", sorted(CODECS))
@given(notes=grid_notes(max_step=200), data=st.data())
@property_test
def test_decoding_ignores_the_special_tokens_a_model_can_emit(name: str, notes, data) -> None:
    codec = build_codec(name)
    tokens = codec.tokenize(_frame(notes, 0.01))
    noisy = list(tokens)
    for special in data.draw(st.lists(st.sampled_from(SPECIAL_TOKENS), max_size=8)):
        noisy.insert(data.draw(st.integers(0, len(noisy))), special)

    pd.testing.assert_frame_equal(codec.untokenize(noisy), codec.untokenize(tokens))


@pytest.mark.parametrize(
    "codec",
    [
        DyadicTimeCodec(time_unit=0.02, n_velocity_bins=16, max_time_step=2.0),
        OneTimeCodec(time_unit=0.005, n_velocity_bins=64),
        OoreCodec(time_unit=0.01, n_velocity_bins=8, max_time_step=0.5),
        BeatCodec(tau=3, bpm=90, n_velocity_bins=32),
    ],
    ids=lambda codec: codec.name,
)
@given(notes=grid_notes(max_step=200))
@property_test
def test_a_codec_rebuilt_from_its_saved_description_tokenizes_identically(codec, notes) -> None:
    rebuilt = codec_from_dict(codec.to_dict())
    frame = _frame(notes, 0.01)

    assert type(rebuilt) is type(codec)
    assert rebuilt.vocab == codec.vocab
    assert rebuilt.tokenize(frame) == codec.tokenize(frame)


@pytest.mark.parametrize("name", EVENT_CODECS)
@given(steps=st.integers(0, 5000))
@property_test
def test_any_silence_is_written_exactly_with_time_shift_tokens(name: str, steps: int) -> None:
    codec = EVENT_CODECS[name][0]()

    tokens = codec.tokenize_time_distance(steps * codec.time_unit)

    assert set(tokens) <= set(codec.time_tokens)
    assert sum(codec.token_to_value(token) for token in tokens) == steps


def test_a_note_still_sounding_when_generation_stops_is_closed_at_the_last_event() -> None:
    codec = DyadicTimeCodec()
    tokens = ["VELOCITY_20", "NOTE_ON_60", "4T", "VELOCITY_20", "NOTE_ON_64", "2T", "NOTE_OFF_64"]

    closed = codec.untokenize(tokens, complete_notes=True)
    dropped = codec.untokenize(tokens)

    assert _on_grid(closed, codec.time_unit) == [(60, 0, 6), (64, 4, 6)]
    assert _on_grid(dropped, codec.time_unit) == [(64, 4, 6)]


def test_the_oore_codec_writes_a_velocity_only_when_it_changes() -> None:
    codec = OoreCodec()
    loud = 100
    notes = _frame([(60, 0, 10, loud), (62, 20, 30, loud), (64, 40, 50, 30)], codec.time_unit)

    tokens = codec.tokenize(notes)

    assert [token for token in tokens if token.startswith("VELOCITY")] == [
        codec.velocity_bin_to_token(_velocity_bin(codec, loud)),
        codec.velocity_bin_to_token(_velocity_bin(codec, 30)),
    ]
    assert _on_grid(codec.untokenize(tokens), codec.time_unit) == [(60, 0, 10), (62, 20, 30), (64, 40, 50)]


def test_a_beat_piece_encoded_at_its_own_tempo_decodes_on_that_tempo_grid() -> None:
    codec = BeatCodec()
    bpm = 90
    time_unit = codec.time_unit_for_bpm(bpm)
    notes = [(60, 0, 4, 80), (64, 4, 6, 70), (67, 6, 12, 60)]

    tokens = codec.tokenize(_frame(notes, time_unit), bpm=bpm)

    assert tokens[0] == codec.tempo_bin_to_token(codec.bpm_to_tempo_bin(bpm))
    decoded = codec.untokenize(tokens, bpm=bpm)
    assert _on_grid(decoded, time_unit) == [(60, 0, 4), (64, 4, 6), (67, 6, 12)]


def test_an_unknown_codec_name_is_rejected_with_the_known_names() -> None:
    with pytest.raises(ValueError, match="beat, dyadic, one_time, oore"):
        build_codec("midi-like")
