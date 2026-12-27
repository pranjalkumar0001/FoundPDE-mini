# 1D Advection Equation — Mathematical and Numerical Notes

## 1. Objective

The objective is to numerically solve the one-dimensional linear advection equation:

$$
\boxed{\frac{\partial u}{\partial t}=-c\frac{\partial u}{\partial x}}
$$

using the **explicit first-order upwind finite-difference scheme**.

The solver will simulate the transport of a spatial profile at a constant velocity, subject to periodic boundary conditions.

The implementation will later be used to generate numerical solutions for the FoundPDE-mini project.

---

## 2. Governing PDE

The one-dimensional linear advection equation is:

$$
u_t=-cu_x
$$

or equivalently:

$$
\boxed{u_t+cu_x=0}
$$

where:

- $u(x,t)$ is the transported quantity.
- $x$ is the spatial coordinate.
- $t$ is time.
- $c$ is the constant transport velocity.

### Physical interpretation

The equation describes a profile moving through space without changing its shape in the exact continuous solution.

For example, imagine a concentration profile moving through a medium at a constant velocity.

Unlike the heat equation:

- Heat equation: diffusion spreads and smooths the profile.
- Advection equation: transport moves the profile without diffusing it.

The sign of $c$ determines the direction of propagation:

- $c>0$: transport towards the right.
- $c<0$: transport towards the left.
- $c=0$: no transport.

---

## 3. Initial and Boundary Conditions

For the initial validation, use a sinusoidal initial condition:

$$
u(x,0)=\sin\left(\frac{2\pi x}{L}\right)
$$

where $L$ is the length of the spatial domain.

Use periodic boundary conditions:

$$
u(0,t)=u(L,t)
$$

Periodic boundaries mean that the right end of the domain connects back to the left end.

This is useful for testing transport without introducing artificial boundary effects.

---

## 4. Analytical Solution

We start with:

$$
u_t+cu_x=0
$$

The equation states that the value of $u$ remains constant along trajectories satisfying:

$$
\frac{dx}{dt}=c
$$

Integrating:

$$
x-ct=\text{constant}
$$

Therefore, the general analytical solution is:

$$
\boxed{u(x,t)=f(x-ct)}
$$

where $f(x)$ is the initial condition.

For the sinusoidal initial condition:

$$
f(x)=\sin\left(\frac{2\pi x}{L}\right)
$$

the exact solution becomes:

$$
\boxed{
u(x,t)=\sin\left(\frac{2\pi(x-ct)}{L}\right)
}
$$

### Interpretation

The profile moves to the right when $c>0$ and to the left when $c<0$.

Its amplitude does not decay in the exact solution.

This gives us an analytical reference against which we can validate the numerical solver.

---

## 5. Discretisation of Space and Time

A computer cannot directly evaluate continuous derivatives. We represent the spatial and temporal domains using discrete grid points.

### Spatial grid

$$
x_i=i\Delta x
$$

where:

- $i$ is the spatial index.
- $\Delta x$ is the distance between adjacent grid points.

For a periodic domain with $N_x$ points:

$$
\Delta x=\frac{L}{N_x}
$$

$$
x_i=i\Delta x,\qquad i=0,1,\ldots,N_x-1
$$

The endpoint $L$ is excluded because it represents the same periodic location as $x=0$.

### Temporal grid

$$
t_n=n\Delta t
$$

where:

- $n$ is the time-step index.
- $\Delta t$ is the time interval between successive steps.

### Meaning of the notation

The notation $u_i^n$ represents the solution at spatial position $i$ and time step $n$.

For example:

- $u_{i-1}^{n}$: value at the left neighbouring point at the current time.
- $u_i^n$: value at the current spatial point at the current time.
- $u_{i+1}^{n}$: value at the right neighbouring point at the current time.
- $u_i^{n+1}$: value at the same spatial point at the next time step.

The spatial index $i$ identifies position, whereas the temporal index $n$ identifies time.

---

## 6. Derivation of the Upwind Finite-Difference Scheme

We begin with:

$$
u_t+cu_x=0
$$

We need numerical approximations for both derivatives.

### 6.1 Forward difference in time

We want to calculate the solution at the next time step using the current solution.

Therefore, approximate the time derivative using a forward difference:

$$
\boxed{
u_t\approx\frac{u_i^{n+1}-u_i^n}{\Delta t}
}
$$

This approximation is first-order accurate in time:

$$
O(\Delta t)
$$

### 6.2 Direction-dependent difference in space

The spatial derivative requires more care.

For positive velocity ($c>0$), information travels from left to right.

Therefore, the information arriving at position $i$ comes from its left neighbour.

We use the backward spatial difference:

$$
\boxed{
u_x\approx\frac{u_i^n-u_{i-1}^n}{\Delta x}
}
$$

This is also first-order accurate:

$$
O(\Delta x)
$$

The choice of the left neighbour is not arbitrary. It follows from the direction of information propagation.

For negative velocity ($c<0$), information travels from right to left. In that case, we use a forward spatial difference instead.

### 6.3 Substitution into the PDE

For $c>0$, substitute the finite-difference approximations into:

$$
u_t+cu_x=0
$$

This gives:

$$
\frac{u_i^{n+1}-u_i^n}{\Delta t}
+
c\frac{u_i^n-u_{i-1}^n}{\Delta x}=0
$$

Multiply by $\Delta t$:

$$
u_i^{n+1}-u_i^n+
\frac{c\Delta t}{\Delta x}
(u_i^n-u_{i-1}^n)=0
$$

Rearrange:

$$
u_i^{n+1}
=
u_i^n-
\frac{c\Delta t}{\Delta x}
(u_i^n-u_{i-1}^n)
$$

Define the Courant number:

$$
\boxed{C=\frac{c\Delta t}{\Delta x}}
$$

The final update equation is:

$$
\boxed{
u_i^{n+1}=u_i^n-C(u_i^n-u_{i-1}^n)
}
$$

This is the explicit first-order upwind scheme for positive velocity.

### 6.4 Negative velocity

For $c<0$, use the forward spatial difference:

$$
u_x\approx\frac{u_{i+1}^n-u_i^n}{\Delta x}
$$

Substitution gives:

$$
\boxed{
u_i^{n+1}=u_i^n-C(u_{i+1}^n-u_i^n)
}
$$

where $C=c\Delta t/\Delta x$ is now negative.

The implementation should select the spatial difference according to the sign of the velocity.

---

## 7. Understanding the Courant Number

The Courant number is defined as:

$$
\boxed{C=\frac{c\Delta t}{\Delta x}}
$$

It represents the ratio between:

- Distance travelled by the transported profile during one time step.
- Spatial grid spacing.

For positive velocity:

$$
C=\frac{\text{distance travelled in one time step}}{\Delta x}
$$

For example:

- $C=0.5$: information travels half a grid spacing in one time step.
- $C=1$: information travels exactly one grid spacing.
- $C>1$: information travels more than one grid spacing in one time step.

The Courant number plays an important role in the stability of the numerical method.

---

## 8. Stability Condition — CFL Condition

For the explicit first-order upwind scheme, the stability condition is:

$$
\boxed{|C|\leq 1}
$$

Substituting the definition of $C$:

$$
\left|\frac{c\Delta t}{\Delta x}\right|\leq1
$$

Therefore:

$$
\boxed{
\Delta t\leq\frac{\Delta x}{|c|}
}
$$

This is the Courant–Friedrichs–Lewy (CFL) condition for the one-dimensional linear advection equation with the upwind scheme.

### Why is this important?

The numerical method must account for information travelling between grid points.

If the time step is too large, the numerical scheme cannot reliably represent the propagation using its available spatial information.

Therefore, the solver must enforce the CFL restriction.

### Difference from the heat equation

For the heat equation, the FTCS stability restriction was:

$$
\Delta t\leq\frac{\Delta x^2}{2\nu}
$$

For advection, the upwind stability restriction is:

$$
\Delta t\leq\frac{\Delta x}{|c|}
$$

The heat-equation time-step restriction scales with $\Delta x^2$, whereas the advection restriction scales with $\Delta x$.

---

## 9. Numerical Accuracy and Diffusion

The upwind scheme is:

- First-order accurate in time.
- First-order accurate in space.

Its leading numerical error introduces artificial numerical diffusion.

This means the numerical profile may gradually become smoother and lose amplitude, even though the exact advection solution preserves its shape.

This is an important distinction:

**Physical diffusion** is part of a PDE, whereas **numerical diffusion** is introduced by the discretisation method.

We should expect some difference between the exact and numerical profiles, particularly on coarse grids.

Grid refinement will help us investigate how this error changes as the spatial resolution increases.

---

## 10. NumPy Implementation Logic

The implementation will be placed in:

`src/pde/advection.py`

The solver will follow these steps:

1. Validate the velocity, domain length, grid size, final time and requested time step.
2. Construct the periodic spatial grid.
3. Calculate the maximum stable time step using the CFL condition.
4. Choose a stable time step.
5. Construct the initial condition.
6. Allocate the solution array.
7. Advance the solution using the upwind update equation.
8. Return the spatial grid, time grid and numerical solution.

### Periodic boundary handling

The periodic grid connects its two ends.

For positive velocity, the left neighbour of the first point is the last point.

For negative velocity, the right neighbour of the last point is the first point.

NumPy's `np.roll()` can implement this periodic indexing.

For example:

```python
np.roll(u, 1)
```

gives the left neighbour at every grid point.

```python
np.roll(u, -1)
```

gives the right neighbour at every grid point.

### Expected output

The solver should return:

- `x`: spatial grid, shape `(nx,)`.
- `t`: time grid, shape `(n_steps + 1,)`.
- `u`: numerical solution, shape `(n_steps + 1, nx)`.

The element `u[n, i]` represents the numerical solution at time `t[n]` and position `x[i]`.

---

## 11. Validation Plan

The numerical solver must be validated before it is used for dataset generation.

### 11.1 Analytical comparison

Compare the numerical solution against:

$$
u(x,t)=\sin\left(\frac{2\pi(x-ct)}{L}\right)
$$

Calculate:

Maximum absolute error:

$$
E_\infty=\max_i|u_i^{num}-u_i^{exact}|
$$

Relative $L_2$ error:

$$
E_{L_2}=
\frac{\|u^{num}-u^{exact}\|_2}
{\|u^{exact}\|_2}
$$

### 11.2 Transport direction

Verify that:

- Positive $c$ moves the profile to the right.
- Negative $c$ moves the profile to the left.

### 11.3 Shape and amplitude

Compare the numerical and analytical profiles.

Investigate numerical diffusion and amplitude loss.

### 11.4 Grid refinement

Repeat the simulation with increasing spatial resolutions, for example:

$$
N_x=32,\ 64,\ 128,\ 256
$$

Measure the numerical error at each resolution.

Since the upwind scheme is first-order accurate in space and time, the expected convergence behaviour should be investigated rather than assumed from the spatial discretisation alone.

### 11.5 CFL stability

Test values of the Courant number:

$$
C=0.45,\quad 0.75,\quad 1.0,\quad 1.1
$$

The first three satisfy the stability restriction; the last violates it.

The solver should reject an explicitly requested unstable time step.

### 11.6 Periodic boundary behaviour

Verify that transport across one boundary correctly reappears at the opposite boundary.

---

## 12. Limitations

The first-order upwind scheme is intentionally simple and robust, but it has limitations:

1. It introduces numerical diffusion.
2. It may smear sharp gradients.
3. It is only first-order accurate.
4. Its stable time step depends on the CFL condition.
5. The current implementation assumes constant transport velocity.

Higher-order methods can be explored later, but the first objective is to establish a correct and well-validated baseline solver.

---

## 13. Relevance to FoundPDE-mini

The advection equation is the second PDE family in the initial implementation stage.

It introduces a different mathematical behaviour from the heat equation:

| Property | Heat equation | Advection equation |
|---|---|---|
| Main behaviour | Diffusion | Transport |
| Exact profile | Amplitude decays | Profile translates |
| Numerical method | FTCS | Upwind |
| Stability restriction | $r\leq 1/2$ | $|C|\leq1$ |
| Leading scheme accuracy | First order in time, second in space | First order in time and space |

Implementing both gives the project two distinct PDE families and helps establish a reusable numerical data-generation pipeline.

The next stage after validation will be viscous Burgers' equation, which combines nonlinear advection and diffusion.
