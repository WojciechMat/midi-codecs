"""Turn uploaded MIDI bytes into the note table the codecs tokenize.

The training sets are the fortepyan ``*-sustain-v2`` tables: note-on and
note-off become ``start`` and ``end`` in seconds, and a held sustain pedal
(CC64) extends those ends. A prompt has to be built the same way, as
this is the way the model is trained.
"""

from typing import Protocol
from pathlib import Path

import pandas as pd

NOTE_COLUMNS = ["start", "end", "pitch", "velocity"]


class NotePreprocessor(Protocol):
    """MIDI bytes to a note table.

    The returned frame has columns ``start``, ``end``, ``pitch``, and
    ``velocity``. Times are seconds.
    """

    def __call__(self, midi: bytes) -> pd.DataFrame:
        """Parse ``midi`` into note rows."""


class FortepyanPreprocessor:
    """Parse MIDI with fortepyan, including its sustain-pedal processing.

    Pitches outside ``pitch_min``..``pitch_max`` are rejected. The dyadic codec
    only has tokens for the 88 piano keys (21-108); anything else would become
    an unknown token and could not be sent to the model.
    """

    def __init__(self, *, pitch_min: int = 21, pitch_max: int = 108) -> None:
        if pitch_min > pitch_max:
            raise ValueError("pitch_min cannot be greater than pitch_max.")
        self.pitch_min = pitch_min
        self.pitch_max = pitch_max

    def __call__(self, midi: bytes) -> pd.DataFrame:
        """Return sustain-processed note rows sorted by onset, then pitch.

        Raises:
            ValueError: If ``midi`` is empty, not a readable MIDI file, has no
                notes, or contains a pitch outside the configured range.
        """

        if not isinstance(midi, (bytes, bytearray)) or not bytes(midi):
            raise ValueError("midi must be non-empty MIDI bytes.")

        frame = _read_with_fortepyan(bytes(midi))
        if frame.empty:
            raise ValueError("The MIDI file contains no notes.")

        pitches = frame["pitch"].astype(int)
        outside = sorted(set(pitches[(pitches < self.pitch_min) | (pitches > self.pitch_max)].tolist()))
        if outside:
            raise ValueError(
                f"MIDI pitches {outside} are outside {self.pitch_min}-{self.pitch_max}. "
                "The piano codecs have no tokens for those keys."
            )

        frame = frame.loc[:, NOTE_COLUMNS].copy()
        frame["pitch"] = frame["pitch"].astype(int)
        frame["velocity"] = frame["velocity"].astype(int)
        frame["start"] = frame["start"].astype(float)
        frame["end"] = frame["end"].astype(float)
        return frame.sort_values(["start", "pitch"], kind="stable").reset_index(drop=True)


def _read_with_fortepyan(midi: bytes) -> pd.DataFrame:
    try:
        from fortepyan import MidiPiece
    except ImportError as error:
        raise RuntimeError("Install fortepyan to preprocess MIDI the way the training sets were built.") from error

    import tempfile

    # MidiPiece.from_file only accepts a filesystem path. The service boundary is bytes.
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
        handle.write(midi)
        path = handle.name
    try:
        try:
            piece = MidiPiece.from_file(path)
        except ValueError:
            raise
        except Exception as error:
            detail = str(error).strip() or type(error).__name__
            raise ValueError(f"Could not parse MIDI file: {detail}") from error
    finally:
        Path(path).unlink(missing_ok=True)

    frame = piece.df
    missing = [column for column in NOTE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"fortepyan returned notes without columns: {missing}.")
    return frame
