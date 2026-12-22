import numpy as np
import pytest

from src.pde.heat import solve_heat


# --------------------------------------------------
# 1. Basic output tests
# --------------------------------------------------

def test_solution_shape():
    """Check that the solver returns arrays of the expected shapes."""

    nx = 64
    x, t, u = solve_heat(nx=nx, t_end=0.1)

    assert x.shape == (nx,)
    assert t.ndim == 1
    assert u.shape == (len(t), nx)

    assert t[0] == 0.0
    assert np.isclose(t[-1], 0.1)


def test_initial_condition():
    """Check that the initial numerical solution matches the default IC."""

    x, t, u = solve_heat(nx=64, t_end=0.1)

    expected = np.sin(2 * np.pi * x)

    np.testing.assert_allclose(u[0], expected)


def test_custom_initial_condition():
    """Check that a user-provided initial condition is used correctly."""

    def initial_condition(x):
        return np.cos(2 * np.pi * x) + 2

    x, t, u = solve_heat(
        nx=64,
        t_end=0.1,
        initial_condition=initial_condition,
    )

    expected = initial_condition(x)

    np.testing.assert_allclose(u[0], expected)


# --------------------------------------------------
# 2. Analytical correctness test
# --------------------------------------------------

def test_analytical_solution():
    """
    Compare the numerical solution with the exact solution
    for the default sinusoidal initial condition.

    Exact solution:
        u(x,t) = exp(-nu*(2*pi/L)^2*t) * sin(2*pi*x/L)
    """

    nu = 0.1
    L = 1.0
    t_end = 0.1

    x, t, u = solve_heat(
        nu=nu,
        L=L,
        nx=128,
        t_end=t_end,
    )

    exact = (
        np.exp(-nu * (2 * np.pi / L) ** 2 * t_end)
        * np.sin(2 * np.pi * x / L)
    )

    max_error = np.max(np.abs(u[-1] - exact))

    assert max_error < 0.002


# --------------------------------------------------
# 3. Stability test
# --------------------------------------------------

def test_unstable_time_step_rejected():
    """The solver must reject a time step above the FTCS limit."""

    nu = 0.1
    L = 1.0
    nx = 64

    dx = L / nx
    dt_max = 0.5 * dx**2 / nu

    with pytest.raises(ValueError, match="Unstable time step"):
        solve_heat(
            nu=nu,
            L=L,
            nx=nx,
            t_end=0.1,
            dt=2 * dt_max,
        )


# --------------------------------------------------
# 4. Parameter validation tests
# --------------------------------------------------

@pytest.mark.parametrize("nu", [0, -0.1, np.inf, np.nan])
def test_invalid_diffusion_coefficient(nu):
    with pytest.raises(ValueError):
        solve_heat(nu=nu)


@pytest.mark.parametrize("L", [0, -1, np.inf, np.nan])
def test_invalid_domain_length(L):
    with pytest.raises(ValueError):
        solve_heat(L=L)


@pytest.mark.parametrize("nx", [0, 1, 2, 3.5, True])
def test_invalid_spatial_grid_size(nx):
    with pytest.raises(ValueError):
        solve_heat(nx=nx)


@pytest.mark.parametrize("t_end", [0, -0.1, np.inf, np.nan])
def test_invalid_final_time(t_end):
    with pytest.raises(ValueError):
        solve_heat(t_end=t_end)


@pytest.mark.parametrize("dt", [0, -0.1, np.inf, np.nan])
def test_invalid_time_step(dt):
    with pytest.raises(ValueError):
        solve_heat(dt=dt)


# --------------------------------------------------
# 5. Initial condition validation tests
# --------------------------------------------------

def test_non_callable_initial_condition():
    """Reject an initial condition that is not a function."""

    with pytest.raises(TypeError):
        solve_heat(initial_condition=5)


def test_wrong_initial_condition_shape():
    """Reject an initial condition with the wrong array shape."""

    def bad_initial_condition(x):
        return np.zeros(10)

    with pytest.raises(ValueError, match="shape"):
        solve_heat(nx=64, initial_condition=bad_initial_condition)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_initial_condition(bad_value):
    """Reject initial conditions containing NaN or infinity."""

    def bad_initial_condition(x):
        u0 = np.zeros_like(x)
        u0[0] = bad_value
        return u0

    with pytest.raises(ValueError, match="finite"):
        solve_heat(nx=64, initial_condition=bad_initial_condition)


# --------------------------------------------------
# 6. Conservation test
# --------------------------------------------------

def test_mean_is_conserved():
    """
    For periodic boundary conditions, diffusion redistributes
    the solution but does not change its spatial mean.
    """

    def initial_condition(x):
        return np.cos(2 * np.pi * x) + 2

    x, t, u = solve_heat(
        nx=64,
        t_end=0.1,
        initial_condition=initial_condition,
    )

    initial_mean = np.mean(u[0])
    final_mean = np.mean(u[-1])

    np.testing.assert_allclose(
        final_mean,
        initial_mean,
        atol=1e-12,
    )