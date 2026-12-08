from midi_codecs.dyadic_time_codec import DyadicTimeCodec


class OneTimeCodec(DyadicTimeCodec):
    """Dyadic codec restricted to a single ``1T`` time-shift token.

    Time between events is expressed by repeating ``1T``, so the sequence
    length grows linearly with silence duration but the time vocabulary
    stays minimal.
    """

    name = "one_time"

    def __init__(
        self,
        *,
        time_unit: float = 0.001,
        n_velocity_bins: int = 128,
        max_time_step: float | None = None,
    ):
        """Build the codec with a single time step.

        Args:
            time_unit: Seconds per time step (quantization grid).
            n_velocity_bins: Number of velocity bins.
            max_time_step: Ignored; present so configs round-trip through
                the dyadic parameter set.
        """
        del max_time_step
        super().__init__(
            time_unit=time_unit,
            n_velocity_bins=n_velocity_bins,
            max_time_step=time_unit,
        )

    @classmethod
    def _build_time_vocab(
        cls,
        time_unit: float,
        max_time_step: float = 1.0,
    ) -> dict:
        return {
            "time_tokens": [cls.step_to_token(step=1)],
            "step_sizes": [1],
        }
