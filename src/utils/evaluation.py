from scipy.signal import hilbert, correlate
import numpy as np
from typing import Literal

# TODO: It might be nice to implement these using torch, so they can be used more easily.


def phase_difference(
    y1: np.ndarray, y2: np.ndarray, method=Literal["hilbert", "corr"]
) -> float:
    """
    Calculate the phase difference between two signals using the specified method.
    Args:
        y1 (np.ndarray) : First input signal.
        y2 (np.ndarray) : Second input signal.

        method (Literal["hilbert", "corr"], optional) : Method to compute phase difference. Default is "hilbert".
            - "hilbert": Uses the Hilbert transform to compute instantaneous phase
            and returns the mean absolute difference between phases.
            - "corr": Uses cross-correlation to estimate phase shift based on
            the lag of maximum correlation.

    Returns:
        float: The computed phase difference between the two signals.

    Raises:
        ValueError: If an unknown method is passed.

    Notes:
    - For the "hilbert" method: for now assumes data contains only one period.
      Phase wrapping (phase 0 in one and 2pi in other issue) may occur with multiple periods. The unit is radians
    - For the "corr" method: a phase difference in the unit index is returned.
    """

    if method == "hilbert":
        h1, h2 = hilbert(y1), hilbert(y2)

        # TODO: find solution to issue 0-2pi issue for multiple periods (unwrap requires predetermined period);
        # Not huge issue as our data should only ever be 1 period
        instant_phase_1, instant_phase_2 = np.angle(h1), np.angle(h2)
        diff = np.abs(instant_phase_1 - instant_phase_2).mean()
    elif method == "corr":
        c = correlate(y1, y2)
        diff = np.abs(
            np.argmax(c) - len(y1)
        )  # Need to know x to do better than index phase
    else:
        raise ValueError(f"Unknown method (method) passed.")
    return diff
