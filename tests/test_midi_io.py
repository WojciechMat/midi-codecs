import pandas as pd
import pytest

from midi_codecs import FortepyanPreprocessor, notes_to_midi


def test_notes_to_midi_round_trips_through_preprocessor() -> None:
    notes = pd.DataFrame(
        [
            {"start": 0.0, "end": 0.5, "pitch": 60, "velocity": 80},
            {"start": 0.5, "end": 1.0, "pitch": 64, "velocity": 90},
        ]
    )

    midi_bytes = notes_to_midi(notes)
    loaded = FortepyanPreprocessor()(midi_bytes)

    assert len(loaded) == 2
    assert loaded["pitch"].tolist() == [60, 64]
    assert loaded.iloc[0]["start"] == pytest.approx(0.0)
    assert loaded.iloc[0]["end"] == pytest.approx(0.5)
    assert loaded.iloc[1]["start"] == pytest.approx(0.5)
    assert loaded.iloc[1]["end"] == pytest.approx(1.0)


def test_notes_to_midi_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="Cannot write MIDI without columns"):
        notes_to_midi(pd.DataFrame([{"start": 0.0, "end": 1.0, "pitch": 60}]))
