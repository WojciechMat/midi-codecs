import re
import math
from typing import NamedTuple
from collections import defaultdict

import numpy as np
import pandas as pd

from midi_codecs.midi_codec import MidiCodec

# Paper Table 1 / official vocab: 8 time signatures and 15 tempo bins of 20 BPM.
_TIME_SIGNATURES = ("2/2", "2/4", "3/4", "3/8", "4/4", "6/8", "9/8", "UNK")
_TEM_BIN_WIDTH = 20
_TEM_BIN_START = 40
_TEM_NUM_BINS = 15

_STATE_SILENCE = 0
_STATE_ONSET = 1
_STATE_SUSTAIN = 2


class BeatLexicon(NamedTuple):
    pattern_tokens: list[str]
    pitch_tokens: list[str]
    velocity_tokens: list[str]
    instrument_tokens: list[str]
    grid_tokens: list[str]
    time_signature_tokens: list[str]
    tempo_tokens: list[str]


class BeatCodec(MidiCodec):
    """Grid-based MIDI codec following BEAT (Qian et al., ICML 2026).

    Each beat is a fixed-duration unit of ``tau`` grid steps. Active pitches in a
    beat are encoded as ``(PIT, PAT, VEL)`` triples: the first pitch is absolute,
    later pitches are descending intervals, and ``PAT`` is the base-3 code of the
    silence/onset/sustain pattern over the beat. Empty beats emit ``REST`` so the
    sequence stays aligned to a uniform temporal grid.

    ``notes_df`` times are in seconds. The paper's musical beat is recovered by
    choosing ``time_unit`` as the step duration (a 16th note when ``tau=4`` and
    the beat is a quarter note).

    Reference: https://arxiv.org/abs/2604.19532
    """

    name = "beat"

    def __init__(self, **config):
        """Build the codec from BEAT parameters.

        Keyword Args:
            tau: Grid steps per beat. Defaults to 4.
            time_unit: Seconds per grid step. Derived from ``bpm`` when omitted.
            beats_per_bar: Beats per BAR token. Defaults to 4.
            n_velocity_bins: Velocity resolution. Defaults to 128.
            pitch_min: Lowest encodable pitch. Defaults to 0.
            pitch_max: Highest encodable pitch. Defaults to 127.
            bpm: Default tempo used to derive ``time_unit``. Defaults to 120.
            time_signature: Default time signature label. Defaults to "4/4".
        """
        resolved = self._resolve_config(config)
        super().__init__(resolved)

        self.tau = int(resolved["tau"])
        self.time_unit = float(resolved["time_unit"])
        self.beats_per_bar = int(resolved["beats_per_bar"])
        self.n_velocity_bins = int(resolved["n_velocity_bins"])
        self.pitch_min = int(resolved["pitch_min"])
        self.pitch_max = int(resolved["pitch_max"])

        self.lexicon = self._build_lexicon()
        self.pattern_tokens = self.lexicon.pattern_tokens
        self.pitch_tokens = self.lexicon.pitch_tokens
        self.velocity_tokens = self.lexicon.velocity_tokens
        self.instrument_tokens = self.lexicon.instrument_tokens
        self.grid_tokens = self.lexicon.grid_tokens

        self.velocity_bin_edges = np.linspace(
            0,
            128,
            num=self.n_velocity_bins + 1,
            endpoint=True,
        ).astype(int)
        self._build_velocity_decoder()

    @property
    def vocab(self) -> list[str]:
        """Token families in the same order as the original BEAT vocabulary."""
        return (
            self.lexicon.grid_tokens
            + self.lexicon.pattern_tokens
            + self.lexicon.pitch_tokens
            + self.lexicon.velocity_tokens
            + self.lexicon.instrument_tokens
            + self.lexicon.time_signature_tokens
            + self.lexicon.tempo_tokens
        )

    @property
    def n_patterns(self) -> int:
        return 3**self.tau

    @property
    def beat_duration(self) -> float:
        return self.time_unit * self.tau

    def __rich_repr__(self):
        yield "tau", self.tau
        yield "time_unit", self.time_unit
        yield "beats_per_bar", self.beats_per_bar
        yield "vocab_size", len(self.vocab)

    @staticmethod
    def pattern_to_token(pattern_id: int) -> str:
        return f"PAT_{pattern_id}"

    @staticmethod
    def pitch_to_token(value: int) -> str:
        return f"PIT_{value}"

    @staticmethod
    def velocity_bin_to_token(bin_idx: int) -> str:
        return f"VEL_{bin_idx}"

    @staticmethod
    def instrument_to_token(program: int) -> str:
        return f"INS_{program}"

    @staticmethod
    def time_signature_to_token(time_signature: str) -> str:
        return f"TS_{time_signature}"

    @staticmethod
    def tempo_bin_to_token(bin_idx: int) -> str:
        return f"TEM_{bin_idx}"

    @staticmethod
    def token_to_value(token: str) -> int:
        """Return the first integer in a token, or 0 if none is present."""
        match = re.search(r"\d+", token)
        return int(match.group()) if match else 0

    @staticmethod
    def bpm_to_tempo_bin(bpm: float) -> int:
        """Map BPM to the official 15-bin tempo vocabulary."""
        if bpm < _TEM_BIN_START:
            return 0
        return min((int(bpm) - _TEM_BIN_START) // _TEM_BIN_WIDTH + 1, _TEM_NUM_BINS - 1)

    @staticmethod
    def tempo_bin_to_bpm(bin_idx: int) -> int:
        """Return the representative BPM of a tempo bin."""
        if bin_idx <= 0:
            return _TEM_BIN_START - 10
        return _TEM_BIN_START + (bin_idx - 1) * _TEM_BIN_WIDTH + _TEM_BIN_WIDTH // 2

    def time_unit_for_bpm(self, bpm: float) -> float:
        """Seconds per grid step for a quarter-note beat at ``bpm``."""
        return 60.0 / float(bpm) / self.tau

    @staticmethod
    def estimate_bpm(
        notes_df: pd.DataFrame,
        *,
        bpm_min: float = 40.0,
        bpm_max: float = 240.0,
        preferred_bpm_min: float = 70.0,
        preferred_bpm_max: float = 160.0,
    ) -> float:
        """Approximate tempo from note onset times.

        The dataframe has no tempo column, so this uses the median gap between
        successive ``start`` times as a tatum and interprets 1–4 tatums as one
        quarter-note beat. That maps 16th-note streams to a typical musical BPM
        instead of treating every onset as a beat. If the gaps are very irregular,
        onset autocorrelation is used as a fallback period.

        Args:
            notes_df: DataFrame with a ``start`` column in seconds.

        Keyword Args:
            bpm_min: Lowest tempo considered.
            bpm_max: Highest tempo considered.
            preferred_bpm_min: Lower end of the typical musical-beat range.
            preferred_bpm_max: Upper end of the typical musical-beat range.

        Returns:
            Estimated quarter-note tempo in BPM. Returns 120 if there are fewer
            than two distinct onsets.
        """
        if notes_df.empty or "start" not in notes_df.columns:
            return 120.0

        onsets = np.unique(np.asarray(notes_df["start"], dtype=float))
        onsets = onsets[np.isfinite(onsets)]
        if onsets.size < 2:
            return 120.0

        iois = np.diff(onsets)
        iois = iois[(iois > 0.04) & (iois < 3.0)]
        if iois.size == 0:
            return 120.0

        tatum = float(np.median(iois))
        rounded_iois = np.round(iois / 0.01) * 0.01
        n_ioi_clusters = int(np.unique(rounded_iois).size)
        # Mixed 8ths and quarters create a high std but only a few IOI clusters.
        # Autocorrelation is reserved for genuinely irregular performed timing.
        irregular = n_ioi_clusters > 6 and tatum > 0 and (float(np.std(iois)) / tatum) > 0.35
        if iois.size >= 4 and irregular:
            autocorr_period = BeatCodec._onset_autocorr_period(
                onsets,
                bpm_min=bpm_min,
                bpm_max=bpm_max,
            )
            if autocorr_period is not None:
                tatum = autocorr_period

        return BeatCodec._bpm_from_tatum(
            tatum,
            bpm_min=bpm_min,
            bpm_max=bpm_max,
            preferred_bpm_min=preferred_bpm_min,
            preferred_bpm_max=preferred_bpm_max,
        )

    @staticmethod
    def _onset_autocorr_period(
        onsets: np.ndarray,
        *,
        bpm_min: float,
        bpm_max: float,
    ) -> float | None:
        """Peak inter-onset periodicity, used when raw IOIs are inconsistent."""
        resolution = 0.01
        duration = float(onsets[-1] - onsets[0])
        if duration <= resolution:
            return None
        n_bins = int(math.ceil(duration / resolution)) + 1
        onset_signal = np.zeros(n_bins, dtype=float)
        bin_idx = np.clip(np.round((onsets - onsets[0]) / resolution).astype(int), 0, n_bins - 1)
        np.add.at(onset_signal, bin_idx, 1.0)
        corr = np.correlate(onset_signal, onset_signal, mode="full")
        corr = corr[len(onset_signal) - 1 :]
        min_lag = max(1, int(round((60.0 / bpm_max) / resolution)))
        max_lag = min(len(corr) - 1, int(round((60.0 / bpm_min) / resolution)))
        if max_lag <= min_lag:
            return None
        peak_lag = min_lag + int(np.argmax(corr[min_lag : max_lag + 1]))
        return peak_lag * resolution

    @staticmethod
    def _bpm_from_tatum(
        tatum: float,
        *,
        bpm_min: float,
        bpm_max: float,
        preferred_bpm_min: float,
        preferred_bpm_max: float,
    ) -> float:
        """Interpret a tatum (typical IOI) as a quarter-note tempo.

        Tries 4, 2, then 1 tatums per beat so 16th-note streams become a
        quarter-note BPM in the usual musical range.
        """
        if tatum <= 0:
            return 120.0
        # A medium-length IOI is already a beat (quarters, not 16ths).
        beat_period_min = 60.0 / preferred_bpm_max
        beat_period_max = 60.0 / preferred_bpm_min
        if beat_period_min <= tatum <= beat_period_max:
            return float(60.0 / tatum)
        for lower, upper in (
            (preferred_bpm_min, preferred_bpm_max),
            (bpm_min, bpm_max),
        ):
            for n_tatums_per_beat in (4, 2, 1, 3):
                bpm = 60.0 / (tatum * n_tatums_per_beat)
                if lower <= bpm <= upper:
                    return float(bpm)
        return 120.0

    @classmethod
    def _resolve_config(cls, config: dict) -> dict:
        resolved = dict(config)
        tau = int(resolved.get("tau", 4))
        resolved.setdefault("tau", tau)
        resolved.setdefault("beats_per_bar", 4)
        resolved.setdefault("n_velocity_bins", 128)
        resolved.setdefault("pitch_min", 0)
        resolved.setdefault("pitch_max", 127)
        resolved.setdefault("time_signature", "4/4")
        if "time_unit" not in resolved:
            bpm = float(resolved.get("bpm", 120))
            resolved["time_unit"] = 60.0 / bpm / tau
        resolved.setdefault("bpm", 60.0 / (float(resolved["time_unit"]) * tau))
        return resolved

    def _build_lexicon(self) -> BeatLexicon:
        """Construct the BEAT token families (Table 1 of the paper)."""
        grid_tokens = ["BAR", "BEAT", "REST"]
        pattern_tokens = [self.pattern_to_token(pattern_id) for pattern_id in range(self.n_patterns)]
        # Relative intervals use the same PIT_* space as absolute MIDI pitches.
        pitch_tokens = [self.pitch_to_token(value) for value in range(0, self.pitch_max + 1)]
        velocity_tokens = [self.velocity_bin_to_token(bin_idx) for bin_idx in range(self.n_velocity_bins)]
        instrument_tokens = [self.instrument_to_token(program) for program in range(129)]
        time_signature_tokens = [self.time_signature_to_token(ts) for ts in _TIME_SIGNATURES]
        tempo_tokens = [self.tempo_bin_to_token(bin_idx) for bin_idx in range(_TEM_NUM_BINS)]

        return BeatLexicon(
            pattern_tokens=pattern_tokens,
            pitch_tokens=pitch_tokens,
            velocity_tokens=velocity_tokens,
            instrument_tokens=instrument_tokens,
            grid_tokens=grid_tokens,
            time_signature_tokens=time_signature_tokens,
            tempo_tokens=tempo_tokens,
        )

    def pattern_to_id(self, states: list[int] | np.ndarray) -> int:
        """Encode a length-τ tri-state vector as an integer in ``[0, 3^τ)``."""
        code = 0
        for state in states:
            code = code * 3 + int(state)
        return code

    def id_to_pattern(self, pattern_id: int) -> list[int]:
        """Decode a pattern id back to a length-τ tri-state vector."""
        states = [0] * self.tau
        value = int(np.clip(pattern_id, 0, self.n_patterns - 1))
        for idx in range(self.tau - 1, -1, -1):
            states[idx] = value % 3
            value //= 3
        return states

    def _build_velocity_decoder(self) -> None:
        self.bin_to_velocity = []
        for it in range(1, len(self.velocity_bin_edges)):
            velocity = (self.velocity_bin_edges[it - 1] + self.velocity_bin_edges[it]) / 2
            self.bin_to_velocity.append(int(velocity))

    def _velocity_to_bin(self, velocity: float) -> int:
        if self.n_velocity_bins == 128:
            return int(np.clip(round(velocity), 0, 127))
        bin_idx = int(np.digitize(velocity, self.velocity_bin_edges) - 1)
        return int(np.clip(bin_idx, 0, self.n_velocity_bins - 1))

    def _bin_to_velocity(self, bin_idx: int) -> int:
        if self.n_velocity_bins == 128:
            return int(np.clip(bin_idx, 0, 127))
        return self.bin_to_velocity[int(np.clip(bin_idx, 0, self.n_velocity_bins - 1))]

    def quantize_frame(self, notes_df: pd.DataFrame, *, time_unit: float | None = None) -> pd.DataFrame:
        """Snap note times to the BEAT grid and bin velocities.

        Args:
            notes_df: DataFrame with columns ``[start, end, pitch, velocity]``.

        Keyword Args:
            time_unit: Grid step in seconds. Defaults to the codec's configured step.

        Returns:
            Quantized frame with ``start_step``, ``end_step``, and ``velocity_bin``.
        """
        step = self.time_unit if time_unit is None else time_unit
        df = notes_df.copy()
        df["start"] = np.round(df["start"] / step) * step
        df["end"] = np.round(df["end"] / step) * step
        df.loc[df["start"] == df["end"], "end"] += step
        df["start_step"] = np.maximum(0, np.round(df["start"] / step)).astype(int)
        df["end_step"] = np.maximum(df["start_step"] + 1, np.round(df["end"] / step)).astype(int)
        df["velocity_bin"] = [self._velocity_to_bin(velocity) for velocity in df["velocity"]]
        return df

    def _collect_beat_patterns(self, notes_df: pd.DataFrame) -> list[dict[int | None, dict[int, dict]]]:
        """Group quantized notes into per-beat, per-instrument pitch patterns."""
        if notes_df.empty:
            return []

        last_step = int(notes_df["end_step"].max())
        n_beats = max(1, math.ceil(last_step / self.tau))
        beats: list[dict[int | None, dict[int, dict]]] = [defaultdict(dict) for _ in range(n_beats)]
        has_instrument = "instrument" in notes_df.columns

        for record in notes_df.to_dict(orient="records"):
            pitch = int(record["pitch"])
            if pitch < self.pitch_min or pitch > self.pitch_max:
                continue

            instrument = int(record["instrument"]) if has_instrument else None
            start_step = int(record["start_step"])
            end_step = int(record["end_step"])
            velocity_bin = int(record["velocity_bin"])

            first_beat = start_step // self.tau
            last_beat = (end_step - 1) // self.tau
            for beat_idx in range(first_beat, last_beat + 1):
                beat_start = beat_idx * self.tau
                overlap_start = max(start_step, beat_start)
                overlap_end = min(end_step, beat_start + self.tau)
                if overlap_start >= overlap_end:
                    continue

                pitch_data = beats[beat_idx][instrument].setdefault(
                    pitch,
                    {"states": [_STATE_SILENCE] * self.tau, "velocities": []},
                )
                states = pitch_data["states"]
                for step in range(overlap_start, overlap_end):
                    local = step - beat_start
                    new_state = _STATE_ONSET if step == start_step else _STATE_SUSTAIN
                    if new_state == _STATE_ONSET or states[local] == _STATE_SILENCE:
                        states[local] = new_state
                pitch_data["velocities"].append(velocity_bin)

        return beats

    def _encode_pitch_items(self, pitch_items: list[tuple[int, int, int]]) -> list[str]:
        """Encode active pitches as descending relative ``(PIT, PAT, VEL)`` triples."""
        ordered = sorted(pitch_items, key=lambda item: item[0], reverse=True)
        tokens: list[str] = []
        previous_pitch: int | None = None
        for pitch, pattern_id, velocity_bin in ordered:
            if previous_pitch is None:
                pitch_code = pitch
            else:
                pitch_code = previous_pitch - pitch
            tokens.append(self.pitch_to_token(pitch_code))
            tokens.append(self.pattern_to_token(pattern_id))
            tokens.append(self.velocity_bin_to_token(velocity_bin))
            previous_pitch = pitch
        return tokens

    def tokenize(
        self,
        notes_df: pd.DataFrame,
        *,
        bpm: float | None = None,
        infer_tempo: bool = False,
    ) -> list[str]:
        """Encode notes as a BEAT token sequence.

        If ``notes_df`` has an ``instrument`` column (MIDI program 0–127, 128 for
        drums), each beat is prefixed with ``INS_*`` tokens as in the paper's
        multi-track layout.

        Args:
            notes_df: DataFrame with columns ``[start, end, pitch, velocity]``.

        Keyword Args:
            bpm: Quarter-note tempo used to build this piece's beat grid. When
                omitted, the codec's configured tempo is used unless
                ``infer_tempo`` is True.
            infer_tempo: If True and ``bpm`` is omitted, estimate tempo from
                note onsets so the grid follows the piece instead of a fixed
                120 BPM clock.

        Returns:
            Token strings grouped by bar and beat. A ``TEM_*`` token is prepended
            when a per-piece tempo is used, so :meth:`untokenize` can recover it.
        """
        piece_bpm = bpm
        if piece_bpm is None and infer_tempo:
            piece_bpm = self.estimate_bpm(notes_df)
        time_unit = self.time_unit if piece_bpm is None else self.time_unit_for_bpm(piece_bpm)

        notes_df = self.quantize_frame(notes_df, time_unit=time_unit)
        beats = self._collect_beat_patterns(notes_df)
        if not beats:
            return []

        tokens: list[str] = []
        if piece_bpm is not None:
            tokens.append(self.tempo_bin_to_token(self.bpm_to_tempo_bin(piece_bpm)))
        for beat_idx, beat_tracks in enumerate(beats):
            if beat_idx % self.beats_per_bar == 0:
                tokens.append("BAR")
            tokens.append("BEAT")

            track_items: list[tuple[int | None, list[tuple[int, int, int]]]] = []
            for instrument, pitches in beat_tracks.items():
                items: list[tuple[int, int, int]] = []
                for pitch, pitch_data in pitches.items():
                    pattern_id = self.pattern_to_id(pitch_data["states"])
                    if pattern_id == 0:
                        continue
                    mean_velocity = float(np.mean(pitch_data["velocities"]))
                    items.append((pitch, pattern_id, self._velocity_to_bin(mean_velocity)))
                if items:
                    track_items.append((instrument, items))

            if not track_items:
                tokens.append("REST")
                continue

            emit_instruments = any(instrument is not None for instrument, _ in track_items)
            track_items.sort(key=self._instrument_sort_key)
            for instrument, items in track_items:
                if emit_instruments:
                    tokens.append(self.instrument_to_token(0 if instrument is None else instrument))
                tokens.extend(self._encode_pitch_items(items))

        return tokens

    @staticmethod
    def _instrument_sort_key(item: tuple[int | None, list[tuple[int, int, int]]]) -> tuple[int, int]:
        instrument = item[0]
        if instrument is None:
            return (0, -1)
        if instrument == 128:
            return (2, 0)
        return (1, instrument)

    def untokenize(
        self,
        tokens: list[str],
        *,
        complete_notes: bool = True,
        bpm: float | None = None,
    ) -> pd.DataFrame:
        """Decode a BEAT token sequence back to a note DataFrame.

        Args:
            tokens: Token strings produced by :meth:`tokenize`.

        Keyword Args:
            complete_notes: If True (default), close notes still active at the
                end of the beat grid. The grid already marks the piece ending,
                so this should stay on for round-trips.
            bpm: Optional tempo override in seconds-to-grid conversion. When
                omitted, a leading ``TEM_*`` token is used if present, otherwise
                the codec's configured ``time_unit``.

        Returns:
            DataFrame with columns ``[start, end, pitch, velocity]``. An
            ``instrument`` column is added when ``INS_*`` tokens are present.
        """
        beats: list[dict[int | None, list[tuple[int, int, int]]]] = []
        current_tracks: dict[int | None, list[tuple[int, int, int]]] | None = None
        current_instrument: int | None = None
        previous_pitch: int | None = None
        pending_pitch: int | None = None
        pending_pattern: int | None = None
        saw_instrument = False
        tempo_bpm = bpm

        def start_beat() -> None:
            nonlocal current_tracks, current_instrument, previous_pitch
            if current_tracks is not None:
                beats.append(current_tracks)
            current_tracks = defaultdict(list)
            current_instrument = None
            previous_pitch = None

        for token in tokens:
            # Tokens like <PAD>, <BOS>, or <PLACEHOLDER_*> belong to the
            # HuggingFace tokenizer layer, not the musical vocabulary.
            if token.startswith("<") or token == "BAR":
                continue
            if token.startswith("TS_"):
                continue
            if token.startswith("TEM_"):
                if bpm is None:
                    tempo_bpm = float(self.tempo_bin_to_bpm(self.token_to_value(token)))
                continue

            if token == "BEAT":
                start_beat()
                continue

            if token == "REST":
                if current_tracks is None:
                    start_beat()
                continue

            if token.startswith("INS_"):
                saw_instrument = True
                if current_tracks is None:
                    start_beat()
                current_instrument = self.token_to_value(token)
                previous_pitch = None
                pending_pitch = None
                pending_pattern = None
                continue

            if token.startswith("PIT_"):
                if current_tracks is None:
                    start_beat()
                pitch_code = self.token_to_value(token)
                if previous_pitch is None:
                    pitch = pitch_code
                else:
                    pitch = previous_pitch - pitch_code
                pending_pitch = pitch
                previous_pitch = pitch
                pending_pattern = None
                continue

            if token.startswith("PAT_"):
                pending_pattern = self.token_to_value(token)
                continue

            if token.startswith("VEL_") and pending_pitch is not None and pending_pattern is not None:
                if current_tracks is None:
                    start_beat()
                assert current_tracks is not None
                if self.pitch_min <= pending_pitch <= self.pitch_max and pending_pattern != 0:
                    velocity_bin = self.token_to_value(token)
                    current_tracks[current_instrument].append((pending_pitch, pending_pattern, velocity_bin))
                pending_pitch = None
                pending_pattern = None

        if current_tracks is not None:
            beats.append(current_tracks)

        time_unit = self.time_unit if tempo_bpm is None else self.time_unit_for_bpm(tempo_bpm)
        notes = self._beats_to_notes(beats, complete_notes=complete_notes, time_unit=time_unit)
        notes_df = pd.DataFrame(notes)
        if notes_df.empty:
            columns = ["pitch", "start", "end", "velocity"]
            if saw_instrument:
                columns.append("instrument")
            return pd.DataFrame(columns=columns)

        if not saw_instrument and "instrument" in notes_df.columns:
            notes_df = notes_df.drop(columns=["instrument"])

        notes_df.loc[notes_df["end"] == notes_df["start"], "end"] += time_unit
        notes_df = notes_df.sort_values(by="pitch", kind="stable")
        notes_df = notes_df.sort_values("start", kind="stable").reset_index(drop=True)
        return notes_df

    def _beats_to_notes(
        self,
        beats: list[dict[int | None, list[tuple[int, int, int]]]],
        *,
        complete_notes: bool,
        time_unit: float,
    ) -> list[dict]:
        n_steps = len(beats) * self.tau
        timelines: dict[tuple[int | None, int], list[tuple[int, int]]] = defaultdict(
            lambda: [(_STATE_SILENCE, 0)] * n_steps
        )

        for beat_idx, tracks in enumerate(beats):
            beat_start = beat_idx * self.tau
            for instrument, items in tracks.items():
                for pitch, pattern_id, velocity_bin in items:
                    velocity = self._bin_to_velocity(velocity_bin)
                    for local, state in enumerate(self.id_to_pattern(pattern_id)):
                        if state == _STATE_SILENCE:
                            continue
                        timelines[(instrument, pitch)][beat_start + local] = (state, velocity)

        notes: list[dict] = []
        last_step = n_steps - 1 if n_steps else 0
        for (instrument, pitch), steps in timelines.items():
            open_start: int | None = None
            open_velocities: list[int] = []
            for step, (state, velocity) in enumerate(steps):
                if state == _STATE_ONSET or (state == _STATE_SUSTAIN and open_start is None):
                    if open_start is not None:
                        notes.append(
                            self._note_record(
                                instrument=instrument,
                                pitch=pitch,
                                start_step=open_start,
                                end_step=step,
                                velocity=open_velocities,
                                time_unit=time_unit,
                            )
                        )
                    open_start = step
                    open_velocities = [velocity]
                elif state == _STATE_SUSTAIN and open_start is not None:
                    open_velocities.append(velocity)
                elif state == _STATE_SILENCE and open_start is not None:
                    notes.append(
                        self._note_record(
                            instrument=instrument,
                            pitch=pitch,
                            start_step=open_start,
                            end_step=step,
                            velocity=open_velocities,
                            time_unit=time_unit,
                        )
                    )
                    open_start = None
                    open_velocities = []

            if open_start is not None and complete_notes:
                notes.append(
                    self._note_record(
                        instrument=instrument,
                        pitch=pitch,
                        start_step=open_start,
                        end_step=last_step + 1,
                        velocity=open_velocities,
                        time_unit=time_unit,
                    )
                )

        return notes

    def _note_record(
        self,
        instrument: int | None,
        pitch: int,
        start_step: int,
        end_step: int,
        velocity: list[int],
        *,
        time_unit: float,
    ) -> dict:
        note = {
            "pitch": pitch,
            "start": start_step * time_unit,
            "end": end_step * time_unit,
            "velocity": int(round(float(np.mean(velocity)))) if velocity else 64,
        }
        if instrument is not None:
            note["instrument"] = instrument
        return note
