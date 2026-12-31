
import numpy as np

from src.pde._timegrid import time_grid


def solve_advection(c=1.0, L=1.0, nx=128, t_end=0.5, dt=None, initial_condition=None, n_save=None, method="upwind"):
    """
    Solve the 1D linear advection equation:

        du/dt + c * du/dx = 0

    using the first-order upwind finite-difference scheme
    with periodic boundary conditions.

    Parameters
    ----------
    c : float
        Constant advection velocity. Can be positive,
        negative, or zero.

    L : float
        Length of the spatial domain.

    nx : int
        Number of spatial grid points. Must be >= 3.

    t_end : float
        Final simulation time.

    dt : float or None
        Requested time step. If None, a stable time step
        is selected automatically.

    initial_condition : callable or None
        Function u0(x) defining the initial condition.
        Defaults to sin(2*pi*x/L).

    method : {"upwind", "spectral"}
        "upwind" is the first-order scheme; it adds numerical
        diffusion. "spectral" shifts each Fourier mode exactly
        and should be used to generate data.

    n_save : int or None
        Number of uniformly spaced times to return, including
        0 and t_end. If None, every time step is returned.

    Returns
    -------
    x : ndarray
        Spatial grid.

    t : ndarray
        Time grid.

    u : ndarray
        Numerical solution, shape (n_steps + 1, nx).
    """

    # 1. Validate input parameters

    if not np.isfinite(c):
        raise ValueError("c must be finite.")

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

    if dt is not None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")

    if method not in ("upwind", "spectral"):
        raise ValueError("method must be 'upwind' or 'spectral'.")

    # 2. Construct spatial grid

    dx = L / nx
    x = np.linspace(0, L, nx, endpoint=False)

    # 3. Determine stable time step

    if c != 0:
        dt_max = dx / abs(c)

        if dt is None:
            dt = 0.9 * dt_max

        elif dt > dt_max * (1.0 + 1e-12):
            raise ValueError(
                f"Unstable time step. dt must be <= {dt_max:.6e}"
            )

    else:
        # No transport occurs when c = 0.
        dt = t_end if dt is None else min(dt, t_end)

    # Adjust time step so that t_end is reached exactly.
    t, n_steps, dt, stride = time_grid(t_end, dt, n_save)

    # 4. Construct initial condition

    if initial_condition is None:
        u0 = np.sin(2 * np.pi * x / L)

    else:
        if not callable(initial_condition):
            raise TypeError("initial_condition must be callable.")

        u0 = np.asarray(initial_condition(x), dtype=float)

    if u0.shape != (nx,):
        raise ValueError(
            f"Initial condition must return shape ({nx},)."
        )

    if not np.all(np.isfinite(u0)):
        raise ValueError(
            "Initial condition must contain only finite values."
        )

    # 5. Allocate solution arrays

    u = np.zeros((len(t), nx), dtype=float)
    u[0] = u0

    # 6. Exact solution u0(x - c t), mode by mode

    if method == "spectral":
        wavenumber = 2 * np.pi * np.fft.rfftfreq(nx, d=dx)
        phase = np.exp(-1j * c * np.outer(t[1:], wavenumber))
        u[1:] = np.fft.irfft(np.fft.rfft(u0) * phase, n=nx, axis=1)
        return x, t, u

    # 7. Upwind time integration

    C = c * dt / dx
    state = u0

    for n in range(1, n_steps + 1):

        if c > 0:
            # Positive velocity: information comes from the left.
            state = state - C * (state - np.roll(state, 1))

        elif c < 0:
            # Negative velocity: information comes from the right.
            state = state - C * (np.roll(state, -1) - state)

        if n % stride == 0:
            u[n // stride] = state

    return x, t, u
