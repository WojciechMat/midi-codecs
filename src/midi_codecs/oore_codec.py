from midi_codecs.dyadic_time_codec import DyadicTimeCodec


class OoreCodec(DyadicTimeCodec):
    """Performance codec from Oore et al.: one time-shift token per length.

    Time is quantized to 8 ms and every shift from ``1T`` to ``125T`` (1 s)
    has its own token. A velocity token is emitted only when the velocity
    bin changes, as in the original ``SET_VELOCITY`` event.
    """

    name = "oore"

    def __init__(
        self,
        *,
        time_unit: float = 0.008,
        n_velocity_bins: int = 32,
        max_time_step: float = 1.0,
    ):
        """Build the codec vocabulary from its time and velocity resolution.

        Args:
            time_unit: Seconds per time step (quantization grid).
            n_velocity_bins: Number of velocity bins.
            max_time_step: Longest single time shift in seconds.
        """
        super().__init__(
            time_unit=time_unit,
            n_velocity_bins=n_velocity_bins,
            max_time_step=max_time_step,
        )

    @classmethod
    def _build_time_vocab(
        cls,
        time_unit: float,
        max_time_step: float = 1.0,
    ) -> dict:
        n_steps = int(round(max_time_step / time_unit))
        step_sizes = list(range(1, n_steps + 1))
        return {
            "time_tokens": [cls.step_to_token(step=step) for step in step_sizes],
            "step_sizes": step_sizes,
        }

    def tokenize(self, notes_df) -> list[str]:
        tokens = []
        current_velocity = None
        for token in super().tokenize(notes_df):
            if token.startswith("VELOCITY"):
                if token == current_velocity:
                    continue
                current_velocity = token
            tokens.append(token)
        return tokens
