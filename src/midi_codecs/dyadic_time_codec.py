import re

import numpy as np
import pandas as pd

from midi_codecs.midi_codec import MidiCodec


class DyadicTimeCodec(MidiCodec):
    """MIDI-like event codec with dyadic (power-of-two) time-shift tokens.

    Notes are encoded as NOTE_ON/NOTE_OFF events with binned velocities.
    Time between events is expressed as a greedy sum of time-shift tokens
    (``1T``, ``2T``, ``4T``, ...) measured in ``time_unit`` seconds.
    """

    name = "dyadic"

    def __init__(
        self,
        *,
        time_unit: float = 0.01,
        n_velocity_bins: int = 32,
        max_time_step: float = 1.0,
    ):
        """Build the codec vocabulary from its time and velocity resolution.

        Args:
            time_unit: Seconds per time step (quantization grid).
            n_velocity_bins: Number of velocity bins.
            max_time_step: Upper bound in seconds for a single time token.
        """
        super().__init__(
            {
                "time_unit": time_unit,
                "n_velocity_bins": n_velocity_bins,
                "max_time_step": max_time_step,
            }
        )
        self.time_unit = time_unit
        self.n_velocity_bins = n_velocity_bins
        self.max_time_step = max_time_step

        self.note_tokens = []
        for pitch in range(21, 109):
            self.note_tokens.append(self.pitch_to_on_token(pitch=pitch))
            self.note_tokens.append(self.pitch_to_off_token(pitch=pitch))

        self.velocity_tokens = [self.velocity_bin_to_token(bin) for bin in range(n_velocity_bins)]

        time_vocab = self._build_time_vocab(time_unit=time_unit, max_time_step=max_time_step)
        self.time_tokens = time_vocab["time_tokens"]
        # Greedy encoding uses the largest dyadic step that still fits.
        self.step_sizes = sorted(time_vocab["step_sizes"], reverse=True)

        self.velocity_bin_edges = np.linspace(
            0,
            128,
            num=self.n_velocity_bins + 1,
            endpoint=True,
        ).astype(int)
        self._build_velocity_decoder()

    @property
    def vocab(self) -> list[str]:
        return self.note_tokens + self.velocity_tokens + self.time_tokens

    def __rich_repr__(self):
        yield "time_unit", self.time_unit
        yield "n_velocity_bins", self.n_velocity_bins
        yield "vocab_size", len(self.vocab)

    @staticmethod
    def pitch_to_on_token(pitch: int) -> str:
        return f"NOTE_ON_{pitch}"

    @staticmethod
    def pitch_to_off_token(pitch: int) -> str:
        return f"NOTE_OFF_{pitch}"

    @staticmethod
    def velocity_bin_to_token(bin: int) -> str:
        return f"VELOCITY_{bin}"

    @staticmethod
    def step_to_token(step: int) -> str:
        return f"{step}T"

    @staticmethod
    def token_to_value(token: str) -> int:
        """Extract the first integer substring (pitch, velocity bin, or time steps)."""
        match = re.search(r"\d+", token)
        return int(match.group()) if match else 0

    @classmethod
    def _build_time_vocab(
        cls,
        time_unit: float,
        max_time_step: float = 1.0,
    ) -> dict:
        """
        Generate time tokens and their mappings.

        Returns:
        dict[str]: Contains time vocabulary and corresponding time step sizes
        """
        time_tokens = []
        step_sizes = []

        dt = time_unit
        step = 1
        while dt < max_time_step:
            time_token = cls.step_to_token(step=step)
            time_tokens.append(time_token)
            step_sizes.append(step)
            dt *= 2
            step *= 2

        time_vocab = {
            "time_tokens": time_tokens,
            "step_sizes": step_sizes,
        }

        return time_vocab

    def quantize_frame(self, notes_df: pd.DataFrame) -> pd.DataFrame:
        """
        Quantize the velocity values in the DataFrame into bins.

        Parameters:
        df (pd.DataFrame): The DataFrame containing MIDI data.

        Returns:
        pd.DataFrame: The quantized DataFrame.
        """
        df = notes_df.copy()
        df["velocity_bin"] = np.digitize(df["velocity"], self.velocity_bin_edges) - 1
        df["start"] = np.round(df["start"] / self.time_unit) * self.time_unit
        df["end"] = np.round(df["end"] / self.time_unit) * self.time_unit

        # Rounding can collapse a note onto one grid tick; keep a one-step duration.
        df.loc[df["start"] == df["end"], "end"] += self.time_unit
        df["duration"] = df["end"] - df["start"]
        return df

    def _build_velocity_decoder(self):
        """
        Build a decoder to convert velocity bins back to velocity values.
        """
        self.bin_to_velocity = []
        for it in range(1, len(self.velocity_bin_edges)):
            velocity = (self.velocity_bin_edges[it - 1] + self.velocity_bin_edges[it]) / 2
            self.bin_to_velocity.append(int(velocity))

    @staticmethod
    def _notes_to_events(notes_df: pd.DataFrame) -> list[dict]:
        """
        Convert MIDI note DataFrame into a list of note-on and note-off events.

        Parameters:
        notes_df (pd.DataFrame): The DataFrame containing MIDI notes after quantization.

        Returns:
        list[dict]: The list of note events.
        """
        note_on_df = notes_df[["start", "pitch", "velocity_bin"]].copy()
        note_off_df = notes_df[["end", "pitch", "velocity_bin"]].copy()

        note_on_df["time"] = note_on_df["start"]
        note_on_df["event"] = "NOTE_ON"
        note_off_df["time"] = note_off_df["end"]
        note_off_df["event"] = "NOTE_OFF"

        note_on_events = note_on_df.to_dict(orient="records")
        note_off_events = note_off_df.to_dict(orient="records")
        note_events = note_off_events + note_on_events

        note_events = sorted(note_events, key=lambda event: event["time"])
        return note_events

    def _time_to_steps(self, dt: float) -> int:
        return int(round(dt / self.time_unit))

    def _steps_to_time(self, steps: int) -> float:
        return steps * self.time_unit

    def tokenize_time_distance(self, dt: float) -> list[str]:
        n_steps = self._time_to_steps(dt)
        remaining_steps = n_steps

        time_tokens = []
        for step in self.step_sizes:
            while remaining_steps >= step:
                time_tokens.append(self.step_to_token(step))
                remaining_steps -= step

        if remaining_steps > 0:
            raise ValueError(
                f"Unable to exactly tokenize time distance: {dt} ({n_steps} steps), remaining: {remaining_steps} steps"
            )

        return time_tokens

    def tokenize(self, notes_df: pd.DataFrame) -> list[str]:
        notes_df = self.quantize_frame(notes_df)
        notes_df = notes_df.sort_values(by="pitch")

        events = self._notes_to_events(notes_df)

        tokens = []
        previous_time = 0

        for event in events:
            dt = event["time"] - previous_time
            time_tokens = self.tokenize_time_distance(dt)
            tokens += time_tokens

            if event["event"] == "NOTE_ON":
                tokens.append(self.velocity_bin_to_token(event["velocity_bin"]))
                tokens.append(self.pitch_to_on_token(event["pitch"]))
            else:
                tokens.append(self.pitch_to_off_token(event["pitch"]))
            previous_time = event["time"]

        return tokens

    def untokenize(self, tokens: list[str], complete_notes: bool = False) -> pd.DataFrame:
        events = []
        current_time = 0.0
        current_velocity = 0

        for token in tokens:
            if re.fullmatch(r"\d+T", token):
                current_time += self.token_to_value(token) * self.time_unit
            elif token.startswith("VELOCITY"):
                current_velocity = self.bin_to_velocity[self.token_to_value(token)]
            elif token.startswith("NOTE_ON"):
                events.append((current_time, "on", self.token_to_value(token), current_velocity))
            elif token.startswith("NOTE_OFF"):
                events.append((current_time, "off", self.token_to_value(token), 0))

        events.sort()
        notes = []
        open_notes = {}

        for time, event_type, pitch, velocity in events:
            if event_type == "on":
                if pitch in open_notes:
                    # Same pitch again: close the hanging note rather than nest it.
                    start, vel = open_notes.pop(pitch)
                    notes.append({"pitch": pitch, "start": start, "end": time, "velocity": vel})
                open_notes[pitch] = (time, velocity)
            elif event_type == "off":
                if pitch in open_notes:
                    start, vel = open_notes.pop(pitch)
                    notes.append({"pitch": pitch, "start": start, "end": time, "velocity": vel})

        if complete_notes:
            for pitch, (start, vel) in open_notes.items():
                notes.append({"pitch": pitch, "start": start, "end": time, "velocity": vel})

        notes_df = pd.DataFrame(notes)
        if not notes_df.empty:
            notes_df.loc[notes_df["end"] == notes_df["start"], "end"] += self.time_unit
            notes_df = notes_df.sort_values(by="pitch", kind="stable")
            notes_df = notes_df.sort_values("start", kind="stable").reset_index(drop=True)

        return notes_df
