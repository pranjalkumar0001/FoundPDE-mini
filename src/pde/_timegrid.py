import numpy as np


def time_grid(t_end, dt, n_save=None):
    """
    Return (t_saved, n_steps, dt_actual, stride).

    dt is the largest step allowed. With n_save, exactly n_save
    uniformly spaced times (including 0 and t_end) are stored and
    every stride-th step is kept. Otherwise every step is stored.
    """

    if n_save is not None and (
        not isinstance(n_save, (int, np.integer))
        or isinstance(n_save, bool)
        or n_save < 2
    ):
        raise ValueError("n_save must be an integer of at least 2.")

    intervals = 1 if n_save is None else n_save - 1

    # The tolerance stops round-off (0.07 / 0.01) adding a step.
    per_interval = max(1, int(np.ceil(t_end / intervals / dt * (1.0 - 1e-12))))

    n_steps = per_interval * intervals
    stride = 1 if n_save is None else per_interval
    t = np.linspace(0.0, t_end, n_steps // stride + 1)

    return t, n_steps, t_end / n_steps, stride
