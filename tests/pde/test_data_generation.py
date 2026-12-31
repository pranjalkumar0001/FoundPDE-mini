import numpy as np
import pytest

from src.pde.advection import solve_advection
from src.pde.burgers import solve_burgers
from src.pde.heat import solve_heat
from src.pde.reaction_diffusion import solve_reaction_diffusion

SOLVERS = [solve_advection, solve_burgers, solve_heat, solve_reaction_diffusion]


@pytest.mark.parametrize("solve", SOLVERS)
def test_saved_times_are_uniform_and_exact(solve):
    _, t, u = solve(nx=64, L=2.0, t_end=1.0, n_save=32)

    assert u.shape == (32, 64)
    np.testing.assert_allclose(t, np.linspace(0.0, 1.0, 32))


@pytest.mark.parametrize("solve", SOLVERS)
def test_saved_states_match_full_run(solve):
    _, t_saved, u_saved = solve(nx=32, t_end=0.1, n_save=5)
    dt = t_saved[1] / np.ceil(t_saved[1] / 1e-4)
    _, _, full = solve(nx=32, t_end=0.1, dt=dt)
    _, _, saved = solve(nx=32, t_end=0.1, dt=dt, n_save=5)

    np.testing.assert_allclose(saved, full[:: (len(full) - 1) // 4], atol=1e-12)


@pytest.mark.parametrize("solve", SOLVERS)
@pytest.mark.parametrize("n_save", [1, 0, 2.5])
def test_invalid_n_save_is_rejected(solve, n_save):
    with pytest.raises(ValueError):
        solve(n_save=n_save)


@pytest.mark.parametrize("solve", SOLVERS)
def test_all_solvers_share_one_grid(solve):
    x = solve(nx=16, L=2.0, t_end=0.01)[0]

    np.testing.assert_allclose(x, np.arange(16) * 0.125)


def test_round_off_does_not_add_a_step():
    _, t, _ = solve_reaction_diffusion(D=0.0, t_end=0.07, dt=0.01)

    assert len(t) == 8


@pytest.mark.parametrize("c", [1.3, -0.7])
def test_spectral_advection_is_exact(c):
    def profile(x):
        return np.sin(np.pi * x) + 0.3 * np.cos(3 * np.pi * x)

    x, t, u = solve_advection(c=c, L=2.0, nx=64, t_end=3.0,
                              n_save=8, method="spectral",
                              initial_condition=profile)

    np.testing.assert_allclose(u, profile(x[None, :] - c * t[:, None]),
                               atol=1e-12)


def test_muscl_is_more_accurate_and_conservative():
    def run(nx, method):
        return solve_burgers(k=1.0, nu=0.01 / np.pi, L=2.0, nx=nx,
                             t_end=0.3, n_save=2, method=method,
                             initial_condition=lambda x: np.sin(np.pi * x))[2]

    reference = run(1024, "muscl")[-1, ::16]
    first = run(64, "rusanov")[-1]
    second = run(64, "muscl")

    assert (np.linalg.norm(second[-1] - reference)
            < 0.5 * np.linalg.norm(first - reference))
    assert np.mean(second[-1]) == pytest.approx(np.mean(second[0]), abs=1e-12)


@pytest.mark.parametrize("solve", [solve_advection, solve_burgers])
def test_unknown_method_is_rejected(solve):
    with pytest.raises(ValueError):
        solve(method="unknown")
