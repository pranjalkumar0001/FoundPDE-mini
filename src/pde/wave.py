import numpy as np

from src.pde._timegrid import time_grid


def solve_wave(beta=0.5, L=1.0, nx=128, t_end=1.0, dt=None,
               initial_condition=None, initial_velocity=None,
               n_save=None, method="spectral", return_velocity=False):
    """
    Solve the 1D wave equation:

        u_tt = beta^2 * u_xx

    with periodic boundary conditions.

    Parameters
    ----------
    beta : float
        Wave speed. Must be finite and non-negative.

    L : float
        Length of the spatial domain. Must be positive.

    nx : int
        Number of spatial grid points. Must be at least 3.

    t_end : float
        Final simulation time. Must be positive.

    dt : float or None
        Largest time step. If None, 0.9 * dx / beta is used.
        For "spectral" it only sets which times are returned.

    initial_condition : callable or None
        u(x, 0). Defaults to sin(2*pi*x/L).

    initial_velocity : callable or None
        u_t(x, 0). Defaults to zero. A non-zero mean makes the
        mean of u drift linearly in time.

    n_save : int or None
        Number of uniformly spaced times to return, including
        0 and t_end. If None, every time step is returned.

    method : {"spectral", "leapfrog"}
        "spectral" solves each Fourier mode exactly and should be
        used to generate data. "leapfrog" is the second-order
        centred finite-difference scheme, stable for CFL <= 1.

    return_velocity : bool
        Also return u_t. Only available with "spectral".

    Returns
    -------
    x : numpy.ndarray, shape (nx,)
    t : numpy.ndarray, shape (nt,)
    u : numpy.ndarray, shape (nt, nx)
    u_t : numpy.ndarray, shape (nt, nx), if return_velocity.
    """

    # 1. Validate input parameters

    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("L must be finite and positive.")

    if (
        not isinstance(nx, (int, np.integer))
        or isinstance(nx, bool)
        or nx < 3
    ):
        raise ValueError("nx must be an integer of at least 3.")

    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("t_end must be finite and positive.")

    if dt is not None and (not np.isfinite(dt) or dt <= 0):
        raise ValueError("dt must be finite and positive.")

    if method not in ("spectral", "leapfrog"):
        raise ValueError("method must be 'spectral' or 'leapfrog'.")

    if return_velocity and method != "spectral":
        raise ValueError("return_velocity requires method='spectral'.")

    # 2. Construct the spatial grid

    dx = L / nx
    x = np.arange(nx) * dx

    # 3. Select the time step (CFL condition: beta * dt / dx <= 1)

    dt_max = dx / beta if beta > 0 else np.inf

    if dt is None:
        dt = 0.9 * dt_max if beta > 0 else t_end

    elif method == "leapfrog" and dt > dt_max * (1.0 + 1e-12):
        raise ValueError(f"Unstable time step. dt must be <= {dt_max:.6e}")

    t, n_steps, dt, stride = time_grid(t_end, dt, n_save)

    # 4. Construct the initial data

    u0 = _initial_field(
        initial_condition, x, np.sin(2 * np.pi * x / L), "initial_condition"
    )
    v0 = _initial_field(
        initial_velocity, x, np.zeros(nx), "initial_velocity"
    )

    # 5. Exact solution, mode by mode

    if method == "spectral":
        omega = beta * 2 * np.pi * np.fft.rfftfreq(nx, d=dx)
        u0_hat = np.fft.rfft(u0)
        v0_hat = np.fft.rfft(v0)

        phase = np.outer(t, omega)
        cos = np.cos(phase)

        # sin(omega t) / omega, equal to t when omega = 0.
        sin_over_omega = t[:, None] * np.sinc(phase / np.pi)

        u = np.fft.irfft(
            u0_hat * cos + v0_hat * sin_over_omega, n=nx, axis=1
        )
        u[0] = u0

        if not return_velocity:
            return x, t, u

        u_t = np.fft.irfft(
            v0_hat * cos - u0_hat * omega * np.sin(phase), n=nx, axis=1
        )
        u_t[0] = v0

        return x, t, u, u_t

    # 6. Leapfrog time integration

    C2 = (beta * dt / dx) ** 2

    def second_difference(w):
        return np.roll(w, -1) - 2.0 * w + np.roll(w, 1)

    u = np.zeros((len(t), nx))
    u[0] = u0

    previous = u0

    # Second-order Taylor step for the first time level.
    current = u0 + dt * v0 + 0.5 * C2 * second_difference(u0)

    for n in range(1, n_steps + 1):

        if n > 1:
            previous, current = current, (
                2.0 * current - previous + C2 * second_difference(current)
            )

        if n % stride == 0:
            u[n // stride] = current

    return x, t, u


def _initial_field(function, x, default, name):
    """Evaluate and validate an initial field on the grid."""

    if function is None:
        return default

    if not callable(function):
        raise TypeError(f"{name} must be callable.")

    values = np.array(function(x), dtype=float)

    if values.shape != x.shape:
        raise ValueError(f"{name} must return shape ({x.size},).")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")

    return values
