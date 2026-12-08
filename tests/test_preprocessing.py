from io import BytesIO

import mido
import pytest

from midi_codecs.preprocessing import FortepyanPreprocessor


def test_preprocessor_extends_a_note_held_with_the_sustain_pedal() -> None:
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend(
        [
            mido.MetaMessage("set_tempo", tempo=500_000, time=0),
            mido.Message("control_change", control=64, value=127, time=0),
            mido.Message("note_on", note=60, velocity=80, time=0),
            mido.Message("note_off", note=60, velocity=0, time=480),
            mido.Message("control_change", control=64, value=0, time=1440),
        ]
    )
    buffer = BytesIO()
    midi.save(file=buffer)

    notes = FortepyanPreprocessor()(buffer.getvalue())

    assert len(notes) == 1
    assert notes.iloc[0]["pitch"] == 60
    assert notes.iloc[0]["start"] == pytest.approx(0.0)
    assert notes.iloc[0]["end"] == pytest.approx(2.0)
