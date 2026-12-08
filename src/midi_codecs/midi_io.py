"""Write a note table as a Standard MIDI File."""

from io import BytesIO
from typing import Any

import pandas as pd

TICKS_PER_BEAT = 480
# 120 BPM. Absolute note times in seconds are converted against this clock.
TEMPO = 500_000
NOTE_COLUMNS = ["start", "end", "pitch", "velocity"]


def notes_to_midi(notes: pd.DataFrame) -> bytes:
    """Write a single-track Standard MIDI File from a note table.

    Args:
        notes: DataFrame with columns ``start``, ``end``, ``pitch``, ``velocity``.
            Times are seconds.

    Returns:
        Standard MIDI File bytes.

    Raises:
        ValueError: If ``notes`` is missing a required column.
        RuntimeError: If ``mido`` is not installed.
    """
    try:
        import mido
    except ImportError as error:
        raise RuntimeError("Install mido to write MIDI files.") from error

    missing = [column for column in NOTE_COLUMNS if column not in notes.columns]
    if missing:
        raise ValueError(f"Cannot write MIDI without columns: {missing}.")

    midi = mido.MidiFile(type=0, ticks_per_beat=TICKS_PER_BEAT)
    midi.tracks.append(_track(mido, notes))
    buffer = BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def _track(mido: Any, notes: pd.DataFrame) -> Any:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))

    events: list[tuple[int, int, Any]] = []
    for record in notes.to_dict(orient="records"):
        start = max(0.0, float(record["start"]))
        end = max(start, float(record["end"]))
        pitch = max(0, min(127, int(record["pitch"])))
        velocity = max(1, min(127, int(record["velocity"])))
        start_tick = int(mido.second2tick(start, TICKS_PER_BEAT, TEMPO))
        end_tick = max(start_tick + 1, int(mido.second2tick(end, TICKS_PER_BEAT, TEMPO)))
        # A note-off sorts before a note-on on the same tick, so a key can be
        # released and struck again without the two events swapping.
        events.append((start_tick, 1, mido.Message("note_on", note=pitch, velocity=velocity, time=0)))
        events.append((end_tick, 0, mido.Message("note_off", note=pitch, velocity=0, time=0)))

    last_tick = 0
    for tick, _, message in sorted(events, key=lambda item: (item[0], item[1])):
        message.time = tick - last_tick
        track.append(message)
        last_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track
