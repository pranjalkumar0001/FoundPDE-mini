
import numpy as np


def solve_reaction_diffusion(D=0.01, r=1.0, L=1.0, nx=128, t_end=1.0, dt=None, initial_condition=None):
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
    # 3. Select a stable time step
    # --------------------------------------------------

    # Sufficient restrictions for the explicit update:
    #
    # D * dt / dx^2 <= 1/2
    # r * dt <= 1
    #
    # These preserve the interval [0, 1] under
    # the assumptions of the Fisher-KPP model.

    dt_limits = []

    if D > 0:
        dt_limits.append(dx**2 / (2.0 * D))

    if r > 0:
        dt_limits.append(1.0 / r)

    if dt_limits:
        dt_max = min(dt_limits)
    else:
        # No diffusion and no reaction.
        # Any positive timestep is mathematically valid.
        dt_max = None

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

    n_steps = max(1,int(np.ceil(t_end / dt_requested)))

    dt_actual = t_end / n_steps

    # --------------------------------------------------
    # 4. Construct the initial condition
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

    # Fisher-KPP normalized concentration restriction.

    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError(
            "Initial condition must satisfy 0 <= u <= 1."
        )

    # --------------------------------------------------
    # 5. Allocate solution array
    # --------------------------------------------------

    t = np.linspace(0.0, t_end, n_steps + 1)

    solution = np.zeros((n_steps + 1, nx), dtype=float)

    solution[0] = u.copy()

    # --------------------------------------------------
    # 6. Explicit FTCS time integration
    # --------------------------------------------------

    for n in range(n_steps):

        u_right = np.roll(u, -1)
        u_left = np.roll(u, 1)

        # Central finite difference for diffusion.

        diffusion = (u_right - 2.0 * u + u_left) / dx**2

        # Logistic reaction term.

        reaction = r * u * (1.0 - u)

        # Forward Euler time update.

        u_next = u + dt_actual * (D * diffusion + reaction)

        solution[n + 1] = u_next

        u = u_next

    return x, t, solution
