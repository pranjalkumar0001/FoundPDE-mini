import numpy as np

from src.pde._timegrid import time_grid


def solve_reaction_diffusion(D=0.01, r=1.0, L=1.0, nx=128, t_end=1.0, dt=None, initial_condition=None, n_save=None):
    """
    Solve the one-dimensional Fisher-KPP reaction-diffusion equation:

        u_t = D * u_xx + r * u * (1 - u)

    using an explicit FTCS finite-difference scheme
    with periodic boundary conditions.

    Parameters
    ----------
    D : float
        Diffusion coefficient. Must be non-negative.

    r : float
        Logistic reaction rate. Must be non-negative.

    L : float
        Length of the spatial domain. Must be positive.

    nx : int
        Number of spatial grid points. Must be at least 3.

    t_end : float
        Final simulation time. Must be positive.

    dt : float or None
        Requested time-step size. If None, a stable
        time-step is selected automatically.

    initial_condition : callable or None
        Function defining u(x, 0).

        If None, the default initial condition is:

            u(x, 0) = 0.5 + 0.2*sin(2*pi*x/L)

        This keeps the solution initially within [0, 1].

        Any finite, non-negative profile is accepted. With
        M = max(1, max u(x, 0)), the solution stays in [0, M].
        Negative data are rejected: solutions of the PDE can
        then blow up in finite time.

    n_save : int or None
        Number of uniformly spaced times to return, including
        0 and t_end. If None, every time step is returned.

    Returns
    -------
    x : numpy.ndarray
        Spatial coordinates. Shape: (nx,).

    t : numpy.ndarray
        Time coordinates. Shape: (n_steps + 1,).

    u : numpy.ndarray
        Numerical solution. Shape: (n_steps + 1, nx).
    """

    # --------------------------------------------------
    # 1. Validate input parameters
    # --------------------------------------------------

    if not np.isfinite(D) or D < 0:
        raise ValueError("D must be a finite non-negative value.")

    if not np.isfinite(r) or r < 0:
        raise ValueError("r must be a finite non-negative value.")

    if not np.isfinite(L) or L <= 0:
        raise ValueError("L must be a finite positive value.")

    if (
        not isinstance(nx, (int, np.integer))
        or isinstance(nx, (bool, np.bool_))
        or nx < 3
    ):
        raise ValueError(
            "nx must be an integer greater than or equal to 3."
        )

    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("t_end must be a finite positive value.")

    if dt is not None:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive value.")

    # --------------------------------------------------
    # 2. Construct the spatial grid
    # --------------------------------------------------

    dx = L / nx

    x = np.linspace(0.0, L, nx, endpoint=False)

    # --------------------------------------------------
    # 3. Construct the initial condition
    # --------------------------------------------------

    if initial_condition is None:

        u = (0.5+ 0.2 * np.sin(2.0 * np.pi * x / L))

    else:

        u = np.asarray(initial_condition(x), dtype=float)

    if u.shape != (nx,):
        raise ValueError(
            "initial_condition must return an array "
            "with shape (nx,)."
        )

    if not np.all(np.isfinite(u)):
        raise ValueError(
            "Initial condition must contain only finite values."
        )

    if np.any(u < 0.0):
        raise ValueError(
            "Initial condition must be non-negative."
        )

    # Upper bound of the invariant region [0, M].

    M = max(1.0, float(u.max()))

    # --------------------------------------------------
    # 4. Select a stable time step
    # --------------------------------------------------

    # Sufficient restriction for the explicit update to
    # preserve [0, M], where M = max(1, max u0):
    #
    # 2 * D * dt / dx^2 + r * dt * max(1, M - 1) <= 1
    #
    # For data in [0, 1] (and up to M = 2) this is
    # 2 * D * dt / dx^2 + r * dt <= 1.

    rate = 2.0 * D / dx**2 + r * max(1.0, M - 1.0)

    # rate == 0 means no diffusion and no reaction,
    # so any positive timestep is valid.
    dt_max = 1.0 / rate if rate > 0 else None

    if dt is None:

        if dt_max is None:
            dt_requested = t_end
        else:
            safety_factor = 0.9
            dt_requested = safety_factor * dt_max

    else:

        dt_requested = dt

        if (
            dt_max is not None
            and dt_requested > dt_max * (1.0 + 1e-12)
        ):
            raise ValueError(
                f"Requested dt={dt_requested:.6e} exceeds "
                f"the sufficient positivity limit "
                f"dt_max={dt_max:.6e}."
            )

    # Adjust the timestep to reach t_end exactly.

    t, n_steps, dt_actual, stride = time_grid(t_end, dt_requested, n_save)

    # --------------------------------------------------
    # 5. Allocate solution array
    # --------------------------------------------------

    solution = np.zeros((len(t), nx), dtype=float)

    solution[0] = u.copy()

    # --------------------------------------------------
    # 6. Explicit FTCS time integration
    # --------------------------------------------------

    for n in range(1, n_steps + 1):

        u_right = np.roll(u, -1)
        u_left = np.roll(u, 1)

        # Central finite difference for diffusion.

        diffusion = (u_right - 2.0 * u + u_left) / dx**2

        # Logistic reaction term.

        reaction = r * u * (1.0 - u)

        # Forward Euler time update.

        u_next = u + dt_actual * (D * diffusion + reaction)

        if n % stride == 0:
            solution[n // stride] = u_next

        u = u_next

    return x, t, solution
