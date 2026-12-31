
import numpy as np

from src.pde._timegrid import time_grid


def _rusanov_flux(u_left, u_right, k):
    """
    Calculate the Rusanov numerical flux for Burgers equation.

    Physical flux:
        F(u) = 0.5 * k * u²

    Characteristic speed:
        a(u) = k * u

    Rusanov flux:
        F_hat = 0.5 * (F_left + F_right)
                - 0.5 * alpha * (u_right - u_left)

    where:
        alpha = max(|k*u_left|, |k*u_right|)
    """

    flux_left = 0.5 * k * u_left**2
    flux_right = 0.5 * k * u_right**2

    alpha = np.maximum(np.abs(k * u_left), np.abs(k * u_right))

    flux = (0.5 * (flux_left + flux_right)- 0.5 * alpha * (u_right - u_left))

    return flux


def _mc_slopes(u):
    """Monotonized-central limited slope (times dx) in each cell."""

    backward = u - np.roll(u, 1)
    forward = np.roll(u, -1) - u

    size = np.minimum(
        0.5 * np.abs(backward + forward),
        2.0 * np.minimum(np.abs(backward), np.abs(forward)),
    )

    return np.where(backward * forward > 0, np.sign(forward) * size, 0.0)


def _burgers_rhs(u, k, nu, dx, method="rusanov"):
    """
    Calculate the spatial operator for viscous Burgers equation.

    Conservative form:
        u_t + F(u)_x = nu * u_xx

    Semi-discrete form:
        du/dt = -dF/dx + nu * u_xx

    Uses:
        - Rusanov numerical flux for nonlinear advection.
        - Central finite difference for diffusion.
        - Periodic boundary conditions.
    """

    # 1. Obtain neighbouring cell values

    u_left = np.roll(u, 1)
    u_right = np.roll(u, -1)

    # 2. Calculate numerical fluxes at cell interfaces

    if method == "muscl":
        half = 0.5 * _mc_slopes(u)
        flux_right = _rusanov_flux(u + half, np.roll(u - half, -1), k)
    else:
        flux_right = _rusanov_flux(u, u_right, k)

    # The left-interface flux of each cell is the
    # right-interface flux of its left neighbour.
    flux_left = np.roll(flux_right, 1)

    # 3. Conservative advection contribution

    advection = -(flux_right - flux_left) / dx

    # 4. Diffusion contribution

    diffusion = nu * (u_left - 2.0 * u + u_right) / dx**2

    # 5. Complete spatial operator

    return advection + diffusion


def solve_burgers(k=1.0, nu=0.01, L=1.0, nx=128, t_end=0.1, dt=None, initial_condition=None, n_save=None, method="rusanov"):
    """
    Solve the 1D viscous Burgers equation:

        du/dt + k*u*du/dx = nu*d²u/dx²

    using a finite-volume spatial discretisation with
    Rusanov numerical flux and SSP-RK2 time integration.

    Periodic boundary conditions are used.

    Parameters
    ----------
    k : float
        Nonlinear advection coefficient. Can be positive,
        negative, or zero.

    nu : float
        Diffusion coefficient. Must be finite and non-negative.

    L : float
        Length of the spatial domain.

    nx : int
        Number of spatial cells. Must be >= 3.

    t_end : float
        Final simulation time.

    dt : float or None
        Requested time step. If None, a stable time step
        is automatically selected.

    initial_condition : callable or None
        Function u0(x) defining the initial condition.
        It is evaluated at cell centres.

        Defaults to sin(2*pi*x/L).

    method : {"rusanov", "muscl"}
        "rusanov" uses first-order interface states. "muscl" uses
        limited linear reconstruction (second order, much less
        numerical diffusion) and should be used to generate data.

    n_save : int or None
        Number of uniformly spaced times to return, including
        0 and t_end. If None, every time step is returned.

    Returns
    -------
    x : ndarray
        Cell-centre coordinates i*dx, shape (nx,).

    t : ndarray
        Time coordinates, shape (n_steps + 1,).

    u : ndarray
        Numerical solution, shape (n_steps + 1, nx).
    """

    # 1. Validate input parameters

    if not np.isfinite(k):
        raise ValueError("k must be finite.")

    if not np.isfinite(nu) or nu < 0:
        raise ValueError("nu must be finite and non-negative.")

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

    if method not in ("rusanov", "muscl"):
        raise ValueError("method must be 'rusanov' or 'muscl'.")

    # 2. Construct the spatial grid

    dx = L / nx

    # Cells are centred on x = i*dx, the grid used by all solvers.
    x = np.arange(nx) * dx

    # 3. Construct initial condition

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

    # 4. Determine stable time step

    # Characteristic speed:
    # a(u) = F'(u) = k*u

    max_speed = np.max(np.abs(k * u0))

    # Advective contribution
    advective_rate = max_speed / dx

    # Diffusive contribution
    diffusive_rate = 2.0 * nu / dx**2

    # Combined sufficient stability restriction
    total_rate = advective_rate + diffusive_rate

    if total_rate > 0:
        dt_max = 0.4 / total_rate
    else:
        # No advection or diffusion.
        dt_max = np.inf

    if dt is None:
        if np.isfinite(dt_max):
            dt = dt_max
        else:
            dt = t_end

    elif dt > dt_max * (1.0 + 1e-12):
        raise ValueError(
            f"Unstable time step. dt must be <= {dt_max:.6e}"
        )

    # Adjust time step so that t_end is reached exactly.
    t, n_steps, dt, stride = time_grid(t_end, dt, n_save)

    # 5. Allocate solution arrays

    u = np.zeros((len(t), nx), dtype=float)
    u[0] = u0

    # 6. SSP-RK2 time integration

    state = u0

    for n in range(1, n_steps + 1):

        # First Forward Euler stage
        stage1 = state + dt * _burgers_rhs(state, k, nu, dx, method)

        # Second Forward Euler stage
        stage2 = stage1 + dt * _burgers_rhs(stage1, k, nu, dx, method)

        # SSP-RK2 combination
        state = 0.5 * state + 0.5 * stage2

        if not np.all(np.isfinite(state)):
            raise FloatingPointError(
                f"Non-finite solution encountered at step {n}."
            )

        if n % stride == 0:
            u[n // stride] = state

    # 7. Return the complete space-time solution

    return x, t, u
