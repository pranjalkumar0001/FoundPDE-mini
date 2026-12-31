
import numpy as np

from src.pde._timegrid import time_grid


def solve_heat(nu=0.1, L=1.0, nx=128, t_end=0.1, dt=None, initial_condition=None, n_save=None):
    """
    Solve the 1D heat equation:

        du/dt = nu * d²u/dx²

    using the FTCS finite-difference scheme with periodic
    boundary conditions.

    Parameters
    ----------
    nu : float
        Diffusion coefficient. Must be finite and positive.

    L : float
        Length of the spatial domain. Must be finite and positive.

    nx : int
        Number of spatial grid points. Must be an integer >= 3.

    t_end : float
        Final simulation time. Must be finite and positive.

    dt : float or None
        Requested time step. If None, a stable time step is
        automatically selected.

    initial_condition : callable or None
        Function u0(x) defining the initial spatial distribution.
        Must return a finite array of shape (nx,).

        Defaults to sin(2*pi*x/L).

    n_save : int or None
        Number of uniformly spaced times to return, including
        0 and t_end. If None, every time step is returned.

    Returns
    -------
    x : ndarray, shape (nx,)
        Spatial grid.

    t : ndarray, shape (n_steps + 1,)
        Time grid, including initial and final times.

    u : ndarray, shape (n_steps + 1, nx)
        Numerical solution at every time and spatial point.

        u[n, i] represents the solution at time t[n]
        and spatial position x[i].
    """

    # 1. Validate input parameters

    if not np.isfinite(nu) or nu <= 0:
        raise ValueError("nu must be finite and positive.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("L must be finite and positive.")

    if not isinstance(nx, (int, np.integer)) or isinstance(nx, bool) or nx < 3:
        raise ValueError("nx must be an integer of at least 3.")

    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("t_end must be finite and positive.")

    if dt is not None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive.")

    # --------------------------------------------------
    # 2. Construct the spatial grid
    # --------------------------------------------------

    dx = L / nx

    # Periodic domain: do not include x = L,
    # because x = 0 and x = L represent the same point.
    x = np.linspace(0, L, nx, endpoint=False)

    # --------------------------------------------------
    # 3. Determine a stable time step
    # --------------------------------------------------

    # FTCS stability condition:
    #
    #     nu * dt / dx² <= 1/2
    #
    dt_max = 0.5 * dx**2 / nu

    if dt is None:
        # Use a safety margin below the stability limit.
        dt = 0.45 * dt_max

    elif dt > dt_max * (1.0 + 1e-12):
        raise ValueError(
            f"Unstable time step. dt must be <= {dt_max:.6e}"
        )

    # Choose an integer number of steps so that
    # the simulation reaches t_end exactly.
    t, n_steps, dt, stride = time_grid(t_end, dt, n_save)

    # --------------------------------------------------
    # 4. Define the initial condition
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 5. Allocate solution arrays
    # --------------------------------------------------

    u = np.zeros((len(t), nx), dtype=float)

    # Store the initial spatial distribution.
    u[0] = u0

    # --------------------------------------------------
    # 6. FTCS time integration
    # --------------------------------------------------

    r = nu * dt / dx**2

    state = u0

    for n in range(1, n_steps + 1):

        state = state + r * (
            np.roll(state, 1)
            - 2 * state
            + np.roll(state, -1)
        )

        if n % stride == 0:
            u[n // stride] = state

    # --------------------------------------------------
    # 7. Return the complete space-time solution
    # --------------------------------------------------

    return x, t, u
