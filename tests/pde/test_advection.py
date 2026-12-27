
import numpy as np
import pytest

from src.pde.advection import solve_advection


# ============================================================
# 1. BASIC OUTPUT TESTS
# ============================================================

def test_output_shapes():
    x, t, u = solve_advection(nx=64, t_end=0.1)

    assert x.shape == (64,)
    assert t.ndim == 1
    assert u.shape == (len(t), 64)
    assert len(t) >= 2


def test_time_grid_starts_at_zero_and_ends_at_t_end():
    _, t, _ = solve_advection(t_end=0.25)

    assert t[0] == 0.0
    np.testing.assert_allclose(t[-1], 0.25)


def test_time_grid_is_strictly_increasing():
    _, t, _ = solve_advection()

    assert np.all(np.diff(t) > 0)


def test_spatial_grid_is_periodic_and_excludes_endpoint():
    L = 2.0
    nx = 64

    x, _, _ = solve_advection(L=L, nx=nx)

    assert x[0] == 0.0
    assert x[-1] < L

    np.testing.assert_allclose(
        np.diff(x),
        L / nx
    )


# ============================================================
# 2. INITIAL CONDITION TESTS
# ============================================================

def test_default_initial_condition():
    L = 1.0

    x, _, u = solve_advection(L=L, nx=64)

    expected = np.sin(2 * np.pi * x / L)

    np.testing.assert_allclose(u[0], expected)


def test_custom_initial_condition():
    def initial_condition(x):
        return 2.0 + np.cos(2 * np.pi * x)

    x, _, u = solve_advection(
        nx=64,
        initial_condition=initial_condition
    )

    np.testing.assert_allclose(
        u[0],
        initial_condition(x)
    )


def test_initial_condition_is_not_modified():
    def initial_condition(x):
        return np.sin(2 * np.pi * x)

    x = np.linspace(0, 1, 64, endpoint=False)
    original = initial_condition(x).copy()

    solve_advection(
        nx=64,
        initial_condition=initial_condition
    )

    np.testing.assert_array_equal(
        initial_condition(x),
        original
    )


# ============================================================
# 3. ANALYTICAL SOLUTION TESTS
# ============================================================

def analytical_solution(x, t, c, L):
    return np.sin(2 * np.pi * (x - c * t) / L)


@pytest.mark.parametrize("c", [1.0, -1.0])
def test_solution_against_analytical_solution(c):
    L = 1.0
    t_end = 0.1

    x, t, u = solve_advection(
        c=c,
        L=L,
        nx=128,
        t_end=t_end
    )

    exact = analytical_solution(x, t_end, c, L)

    max_error = np.max(np.abs(u[-1] - exact))

    # Upwind is first-order accurate, so allow numerical error.
    assert max_error < 0.08


def test_refinement_reduces_error():
    L = 1.0
    c = 1.0
    t_end = 0.1

    errors = []

    for nx in [32, 64, 128]:
        x, t, u = solve_advection(
            c=c,
            L=L,
            nx=nx,
            t_end=t_end
        )

        exact = analytical_solution(x, t_end, c, L)

        error = np.linalg.norm(u[-1] - exact) / np.linalg.norm(exact)
        errors.append(error)

    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


# ============================================================
# 4. TRANSPORT DIRECTION TESTS
# ============================================================

def test_positive_velocity_moves_profile_right():
    nx = 16
    L = 1.0
    dx = L / nx

    initial = np.zeros(nx)
    initial[4] = 1.0

    def initial_condition(x):
        return initial.copy()

    _, _, u = solve_advection(
        c=1.0,
        L=L,
        nx=nx,
        t_end=dx,
        dt=dx,
        initial_condition=initial_condition
    )

    expected = np.roll(initial, 1)

    np.testing.assert_allclose(u[-1], expected)


def test_negative_velocity_moves_profile_left():
    nx = 16
    L = 1.0
    dx = L / nx

    initial = np.zeros(nx)
    initial[4] = 1.0

    def initial_condition(x):
        return initial.copy()

    _, _, u = solve_advection(
        c=-1.0,
        L=L,
        nx=nx,
        t_end=dx,
        dt=dx,
        initial_condition=initial_condition
    )

    expected = np.roll(initial, -1)

    np.testing.assert_allclose(u[-1], expected)


# ============================================================
# 5. PERIODIC BOUNDARY TESTS
# ============================================================

def test_positive_velocity_wraps_across_right_boundary():
    nx = 8
    L = 1.0
    dx = L / nx

    initial = np.zeros(nx)
    initial[-1] = 1.0

    _, _, u = solve_advection(
        c=1.0,
        L=L,
        nx=nx,
        t_end=dx,
        dt=dx,
        initial_condition=lambda x: initial.copy()
    )

    # Last grid point must transport to the first point.
    assert u[-1][0] == pytest.approx(1.0)


def test_negative_velocity_wraps_across_left_boundary():
    nx = 8
    L = 1.0
    dx = L / nx

    initial = np.zeros(nx)
    initial[0] = 1.0

    _, _, u = solve_advection(
        c=-1.0,
        L=L,
        nx=nx,
        t_end=dx,
        dt=dx,
        initial_condition=lambda x: initial.copy()
    )

    # First grid point must transport to the last point.
    assert u[-1][-1] == pytest.approx(1.0)


# ============================================================
# 6. ZERO VELOCITY TESTS
# ============================================================

def test_zero_velocity_preserves_solution():
    def initial_condition(x):
        return np.sin(2 * np.pi * x) + 2.0

    x, t, u = solve_advection(
        c=0.0,
        nx=64,
        t_end=0.2,
        initial_condition=initial_condition
    )

    for n in range(len(t)):
        np.testing.assert_allclose(
            u[n],
            u[0]
        )


def test_zero_velocity_with_custom_time_step():
    _, t, u = solve_advection(
        c=0.0,
        nx=32,
        t_end=0.1,
        dt=0.01
    )

    assert len(t) == 11

    np.testing.assert_allclose(
        u[-1],
        u[0]
    )


# ============================================================
# 7. CONSTANT SOLUTION TESTS
# ============================================================

@pytest.mark.parametrize("c", [1.0, -1.0, 0.0])
def test_constant_initial_condition_is_preserved(c):
    constant_value = 5.0

    _, _, u = solve_advection(
        c=c,
        nx=64,
        t_end=0.1,
        initial_condition=lambda x: np.full_like(
            x, constant_value
        )
    )

    np.testing.assert_allclose(
        u,
        constant_value,
        atol=1e-12
    )


# ============================================================
# 8. CONSERVATION TESTS
# ============================================================

@pytest.mark.parametrize("c", [1.0, -1.0])
def test_spatial_mean_is_conserved(c):
    def initial_condition(x):
        return 2.0 + np.sin(2 * np.pi * x)

    _, _, u = solve_advection(
        c=c,
        nx=64,
        t_end=0.1,
        initial_condition=initial_condition
    )

    initial_mean = np.mean(u[0])
    final_mean = np.mean(u[-1])

    np.testing.assert_allclose(
        final_mean,
        initial_mean,
        atol=1e-12
    )


# ============================================================
# 9. CFL STABILITY TESTS
# ============================================================

@pytest.mark.parametrize("c", [1.0, -1.0])
def test_stable_time_step_is_accepted(c):
    L = 1.0
    nx = 32
    dx = L / nx

    dt_max = dx / abs(c)

    x, t, u = solve_advection(
        c=c,
        L=L,
        nx=nx,
        t_end=0.1,
        dt=dt_max
    )

    assert np.all(np.isfinite(u))


@pytest.mark.parametrize("c", [1.0, -1.0])
def test_unstable_time_step_is_rejected(c):
    L = 1.0
    nx = 32
    dx = L / nx

    dt_max = dx / abs(c)

    with pytest.raises(ValueError, match="Unstable time step"):
        solve_advection(
            c=c,
            L=L,
            nx=nx,
            t_end=0.1,
            dt=1.01 * dt_max
        )


def test_time_step_at_cfl_limit_is_accepted():
    nx = 32
    dx = 1.0 / nx

    _, _, u = solve_advection(
        c=1.0,
        nx=nx,
        t_end=dx,
        dt=dx
    )

    assert np.all(np.isfinite(u))


def test_time_step_slightly_above_cfl_limit_is_rejected():
    nx = 32
    dx = 1.0 / nx

    with pytest.raises(ValueError):
        solve_advection(
            c=1.0,
            nx=nx,
            t_end=dx,
            dt=dx * 1.0001
        )


# ============================================================
# 10. INVALID PHYSICAL PARAMETERS
# ============================================================

@pytest.mark.parametrize("c", [np.nan, np.inf, -np.inf])
def test_invalid_velocity(c):
    with pytest.raises(ValueError):
        solve_advection(c=c)


@pytest.mark.parametrize("L", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_domain_length(L):
    with pytest.raises(ValueError):
        solve_advection(L=L)


@pytest.mark.parametrize("nx", [0, 1, 2, -5, 3.5, True])
def test_invalid_grid_size(nx):
    with pytest.raises(ValueError):
        solve_advection(nx=nx)


@pytest.mark.parametrize(
    "t_end",
    [0, -1, np.nan, np.inf, -np.inf]
)
def test_invalid_final_time(t_end):
    with pytest.raises(ValueError):
        solve_advection(t_end=t_end)


@pytest.mark.parametrize(
    "dt",
    [0, -0.1, np.nan, np.inf, -np.inf]
)
def test_invalid_time_step(dt):
    with pytest.raises(ValueError):
        solve_advection(dt=dt)


# ============================================================
# 11. INVALID INITIAL CONDITION TESTS
# ============================================================

def test_non_callable_initial_condition():
    with pytest.raises(TypeError):
        solve_advection(initial_condition=5)


def test_wrong_initial_condition_shape():
    with pytest.raises(ValueError):
        solve_advection(
            nx=64,
            initial_condition=lambda x: np.zeros(10)
        )


def test_scalar_initial_condition():
    with pytest.raises(ValueError):
        solve_advection(
            nx=64,
            initial_condition=lambda x: 5.0
        )


def test_nan_in_initial_condition():
    def initial_condition(x):
        u = np.sin(2 * np.pi * x)
        u[5] = np.nan
        return u

    with pytest.raises(ValueError):
        solve_advection(
            nx=64,
            initial_condition=initial_condition
        )


def test_infinite_initial_condition():
    def initial_condition(x):
        u = np.sin(2 * np.pi * x)
        u[5] = np.inf
        return u

    with pytest.raises(ValueError):
        solve_advection(
            nx=64,
            initial_condition=initial_condition
        )


# ============================================================
# 12. NUMERICAL SAFETY TESTS
# ============================================================

def test_solution_contains_only_finite_values():
    _, _, u = solve_advection(
        c=1.0,
        nx=64,
        t_end=0.1
    )

    assert np.all(np.isfinite(u))


def test_numerical_solution_does_not_exceed_initial_maximum():
    # For the monotone upwind scheme with CFL <= 1,
    # the solution should not develop new extrema.
    def initial_condition(x):
        return np.sin(2 * np.pi * x)

    _, _, u = solve_advection(
        c=1.0,
        nx=64,
        t_end=0.1,
        initial_condition=initial_condition
    )

    assert np.max(u) <= np.max(u[0]) + 1e-12
    assert np.min(u) >= np.min(u[0]) - 1e-12
