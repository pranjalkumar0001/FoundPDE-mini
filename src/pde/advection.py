
import numpy as np


def solve_advection(c=1.0, L=1.0, nx=128, t_end=0.5, dt=None, initial_condition=None):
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

    # 2. Construct spatial grid

    dx = L / nx
    x = np.linspace(0, L, nx, endpoint=False)

    # 3. Determine stable time step

    if c != 0:
        dt_max = dx / abs(c)

        if dt is None:
            dt = 0.9 * dt_max

        elif dt > dt_max:
            raise ValueError(
                f"Unstable time step. dt must be <= {dt_max:.6e}"
            )

    else:
        # No transport occurs when c = 0.
        dt = t_end if dt is None else min(dt, t_end)

    # Adjust time step so that t_end is reached exactly.
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps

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

    t = np.linspace(0, t_end, n_steps + 1)

    u = np.zeros((n_steps + 1, nx), dtype=float)
    u[0] = u0

    # 6. Upwind time integration

    C = c * dt / dx

    for n in range(n_steps):

        if c > 0:
            # Positive velocity: information comes from the left.
            u[n + 1] = u[n] - C * (u[n] - np.roll(u[n], 1))

        elif c < 0:
            # Negative velocity: information comes from the right.
            u[n + 1] = u[n] - C * (np.roll(u[n], -1) - u[n])

        else:
            # Zero velocity: solution remains unchanged.
            u[n + 1] = u[n]

    return x, t, u
