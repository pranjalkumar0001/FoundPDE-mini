# Reaction-Diffusion Equations

## 1. Introduction

A reaction-diffusion equation describes how a quantity evolves in space and time under the combined influence of two processes:

1. **Diffusion:** Spatial transport caused by concentration gradients.
2. **Reaction:** Local production or consumption of a quantity.

These equations appear in chemical kinetics, biological population dynamics, ecology, combustion and pattern formation.

Let $u(x,t)$ represent a scalar field, such as chemical concentration or population density, at position $x$ and time $t$.

The general one-dimensional reaction-diffusion equation is:

$$
\frac{\partial u}{\partial t}
=
D\frac{\partial^2u}{\partial x^2}+R(u)
$$

Where:

- $D$ is the diffusion coefficient.
- $R(u)$ is the reaction-rate function.
- $u_t$ describes temporal evolution.
- $u_{xx}$ describes spatial diffusion.

The equation combines spatial transport with local dynamics.

---

## 2. Derivation of the Diffusion Term

### 2.1 Fick's First Law

Diffusion transports a substance from regions of higher concentration towards regions of lower concentration.

The diffusive flux is described by Fick's first law:

$$
J=-D\frac{\partial u}{\partial x}
$$

Where:

- $J$ is the quantity transported per unit area per unit time.
- $D$ is the diffusion coefficient.
- The negative sign indicates transport down the concentration gradient.

A positive concentration gradient produces a flux in the negative spatial direction.

### 2.2 Conservation Law

Consider a small spatial interval $[x,x+\Delta x]$.

The amount of substance inside this interval changes because of the difference between incoming and outgoing fluxes.

Without a reaction:

$$
\frac{\partial u}{\partial t}
=
-\frac{\partial J}{\partial x}
$$

Substitute Fick's law:

$$
\frac{\partial u}{\partial t}
=
-\frac{\partial}{\partial x}
\left(-D\frac{\partial u}{\partial x}\right)
$$

For constant diffusion coefficient $D$:

$$
u_t=Du_{xx}
$$

This is the one-dimensional heat equation.

**Important:** If the diffusion coefficient varies spatially, the correct equation is:

$$
u_t=\frac{\partial}{\partial x}
\left(D(x)\frac{\partial u}{\partial x}\right)
$$

It is generally not valid to replace this with $D(x)u_{xx}$.

### 2.3 Physical Interpretation

Diffusion tends to smooth spatial variations.

- Regions with high concentration lose substance through diffusion.
- Regions with low concentration gain substance.
- In a closed periodic or no-flux domain, diffusion alone does not change the total amount of substance.

Diffusion redistributes the quantity rather than creating or destroying it.

---

## 3. Derivation of the Reaction Term

A reaction describes local changes in concentration.

Unlike diffusion, reaction does not require movement between neighbouring spatial locations.

For example, consider a substance $A$ undergoing first-order decay:

$$
A\longrightarrow \text{products}
$$

If the decay rate is proportional to its concentration:

$$
R(u)=-ku
$$

Where $k>0$ is the reaction-rate constant.

In the absence of diffusion:

$$
u_t=-ku
$$

Solving this ordinary differential equation gives:

$$
u(t)=u(0)e^{-kt}
$$

Thus, the concentration decreases exponentially.

More generally, reaction kinetics may be nonlinear:

$$
R(u)=f(u)
$$

Examples include:

- Linear decay: $R(u)=-ku$.
- Constant production: $R(u)=s$.
- Logistic growth: $R(u)=ru(1-u/K)$.
- Nonlinear chemical reactions involving higher powers of concentration.

Reaction can either increase or decrease the local value of $u$.

---

## 4. Combining Diffusion and Reaction

Combining the two mechanisms gives:

$$
u_t=Du_{xx}+R(u)
$$

The diffusion contribution is $Du_{xx}$ and the reaction contribution is $R(u)$.

At each position and time:

$$
\text{Temporal change}
=
\text{Diffusive contribution}
+
\text{Reaction contribution}
$$

Diffusion couples neighbouring spatial locations, while reaction acts locally at each location.

---

## 5. The Fisher-KPP Equation

For our first numerical implementation, we will study the Fisher-KPP equation.

It is obtained by choosing a logistic reaction function:

$$
R(u)=ru\left(1-\frac{u}{K}\right)
$$

Therefore:

$$
u_t=Du_{xx}+ru\left(1-\frac{u}{K}\right)
$$

Where:

- $D>0$: diffusion coefficient.
- $r>0$: intrinsic growth rate.
- $K>0$: carrying capacity.

### 5.1 Normalised Form

For convenience, normalise the concentration by defining:

$$
v=\frac{u}{K}
$$

Then the equation becomes:

$$
v_t=Dv_{xx}+rv(1-v)
$$

We will use this normalised form in our initial implementation and denote the dependent variable by $u$:

$$
u_t=Du_{xx}+ru(1-u)
$$

Here, $u$ is dimensionless and its carrying capacity is one.

### 5.2 Understanding the Logistic Reaction

Consider:

$$
R(u)=ru(1-u)
$$

Assuming $r>0$ and $u\geq0$:

| Concentration | Reaction rate | Interpretation |
|---|---|---|
| $u=0$ | $R=0$ | No population available to grow |
| $0<u<1$ | $R>0$ | Population grows |
| $u=1$ | $R=0$ | Saturation |
| $u>1$ | $R<0$ | Reaction drives concentration down |

At low concentration, $u\ll1$:

$$
ru(1-u)\approx ru
$$

This corresponds approximately to exponential growth.

As $u$ approaches one, the growth rate decreases.

The nonlinear term prevents unlimited local growth.

### 5.3 Equilibrium States

Equilibrium reaction states satisfy:

$$
R(u)=0
$$

Therefore:

$$
ru(1-u)=0
$$

Giving:

$$
u^*=0,\qquad u^*=1
$$

For the reaction-only equation $u_t=ru(1-u)$:

- $u=0$ is unstable.
- $u=1$ is stable.

These statements describe the local reaction dynamics. The full spatial equation also involves diffusion.

---

## 6. Physical Behaviour of the Fisher-KPP Equation

Consider an initially localised population:

$$
u(x,0)=u_0(x)
$$

Suppose the population is concentrated in a small region and nearly zero elsewhere.

Two mechanisms act simultaneously.

**Diffusion**

The concentration spreads into neighbouring regions.

**Reaction**

The population grows wherever the concentration is positive, until it approaches the carrying capacity.

The combined dynamics can produce a travelling front: a transition region separating an approximately unpopulated region from a region approaching saturation.

This is a characteristic behaviour of the Fisher-KPP equation.

### Why This PDE Is Useful

It introduces mathematical behaviour not present in the heat or linear advection equations:

- Nonlinear local dynamics.
- Growth and saturation.
- Interaction between spatial spreading and local production.
- Travelling-front solutions.

It is therefore a useful addition to a PDE dataset intended for symbolic equation discovery.

---

## 7. Dimensional Analysis

Consider the dimensional equation:

$$
u_t=Du_{xx}+ru(1-u)
$$

Here, $u$ is dimensionless because it has been normalised by the carrying capacity.

Let:

- $x$ have dimensions of length $L$.
- $t$ have dimensions of time $T$.

Then:

$$
[u_t]=T^{-1}
$$

And:

$$
[u_{xx}]=L^{-2}
$$

Consequently:

$$
[D]=L^2T^{-1}
$$

And:

$$
[r]=T^{-1}
$$

Both terms on the right-hand side therefore have dimensions of inverse time.

### 7.1 Dimensionless Form

Introduce characteristic scales:

$$
x=L\xi,\qquad t=\frac{\tau}{r}
$$

Then:

$$
u_t=ru_\tau
$$

And:

$$
u_{xx}=\frac{1}{L^2}u_{\xi\xi}
$$

Substitution gives:

$$
ru_\tau=\frac{D}{L^2}u_{\xi\xi}+ru(1-u)
$$

Dividing by $r$:

$$
u_\tau=\frac{D}{rL^2}u_{\xi\xi}+u(1-u)
$$

Define the dimensionless parameter:

$$
\delta=\frac{D}{rL^2}
$$

Thus:

$$
u_\tau=\delta u_{\xi\xi}+u(1-u)
$$

This parameter compares the characteristic timescales of diffusion and reaction.

- Large $\delta$: diffusion is relatively influential.
- Small $\delta$: reaction is relatively influential.

---

## 8. Initial and Boundary Conditions

A PDE does not define a unique solution without suitable initial and boundary conditions.

### 8.1 Initial Condition

For numerical experiments, one possible smooth initial condition is:

$$
u(x,0)=\exp\left[-\frac{(x-x_0)^2}{2\sigma^2}\right]
$$

Where:

- $x_0$ is the centre of the initial concentration.
- $\sigma$ controls the width.

This creates a localised initial population.

For a periodic domain, the Gaussian should be made periodic, or its tails should be sufficiently small at the domain boundaries.

Another option is a smooth periodic initial condition:

$$
u(x,0)=\frac{1}{2}
\left[1+\cos\left(\frac{2\pi x}{L}\right)\right]
$$

This satisfies $0\leq u\leq1$.

### 8.2 Periodic Boundary Conditions

For a periodic domain of length $L$:

$$
u(0,t)=u(L,t)
$$

And:

$$
u_x(0,t)=u_x(L,t)
$$

These conditions ensure that the solution and its first spatial derivative match at the domain boundaries.

Periodic boundary conditions are convenient for our initial solver because they allow the use of cyclic finite differences.

---

## 9. Numerical Discretisation

We will initially use a finite-difference method.

Consider a uniform spatial grid:

$$
x_i=i\Delta x,\qquad i=0,\ldots,N_x-1
$$

Where:

$$
\Delta x=\frac{L}{N_x}
$$

For a periodic grid, the endpoint $x=L$ is excluded because it duplicates $x=0$.

Define the discrete solution:

$$
u_i^n\approx u(x_i,t_n)
$$

Where:

$$
t_n=n\Delta t
$$

### 9.1 Spatial Discretisation

The central finite-difference approximation to the second derivative is:

$$
u_{xx}(x_i,t_n)
\approx
\frac{u_{i+1}^n-2u_i^n+u_{i-1}^n}
{\Delta x^2}
$$

This approximation has second-order spatial accuracy for sufficiently smooth solutions.

### 9.2 Temporal Discretisation

Using Forward Euler:

$$
u_t(x_i,t_n)
\approx
\frac{u_i^{n+1}-u_i^n}{\Delta t}
$$

Substitute both approximations into:

$$
u_t=Du_{xx}+ru(1-u)
$$

To obtain:

$$
\frac{u_i^{n+1}-u_i^n}{\Delta t}
=
D\frac{u_{i+1}^n-2u_i^n+u_{i-1}^n}
{\Delta x^2}
+
ru_i^n(1-u_i^n)
$$

Rearranging:

$$
u_i^{n+1}
=
u_i^n+
\frac{D\Delta t}{\Delta x^2}
\left(u_{i+1}^n-2u_i^n+u_{i-1}^n\right)
+
r\Delta t\,u_i^n(1-u_i^n)
$$

This is the explicit FTCS scheme with a logistic reaction term.

FTCS stands for Forward Time, Central Space.

---

## 10. Periodic Boundary Implementation

For periodic boundary conditions, the neighbouring indices wrap around.

For the first grid point:

$$
u_{-1}^n=u_{N_x-1}^n
$$

For the last grid point:

$$
u_{N_x}^n=u_0^n
$$

In NumPy, this can be implemented using `np.roll`.

```python
u_right = np.roll(u, -1)
u_left = np.roll(u, 1)

diffusion = (
    u_right - 2*u + u_left
) / dx**2

reaction = r * u * (1 - u)

u_next = u + dt * (
    D * diffusion + reaction
)
```

The update is applied to the complete spatial array at every time step.

The right-hand side must be calculated from the old state `u`, not from partially updated values of `u_next`.

---

## 11. Stability and Positivity

The explicit method requires a suitable timestep.

Define the diffusion number:

$$
\alpha=\frac{D\Delta t}{\Delta x^2}
$$

### 11.1 Diffusion Stability

For the one-dimensional FTCS diffusion equation, the standard stability restriction is:

$$
\alpha\leq\frac12
$$

Therefore:

$$
\Delta t\leq\frac{\Delta x^2}{2D}
$$

This is the standard explicit diffusion stability condition.

### 11.2 Reaction Contribution

The reaction term is:

$$
f(u)=ru(1-u)
$$

Its derivative is:

$$
f'(u)=r(1-2u)
$$

For $0\leq u\leq1$:

$$
-r\leq f'(u)\leq r
$$

The reaction term therefore introduces an additional timescale.

The diffusion restriction alone should not be treated as a universal guarantee of stability and positivity for the complete nonlinear update.

### 11.3 A Sufficient Positivity Condition

For the explicit update, write:

$$
u_i^{n+1}
=
(1-2\alpha)u_i^n
+\alpha u_{i+1}^n
+\alpha u_{i-1}^n
+r\Delta t\,u_i^n(1-u_i^n)
$$

Meeting the diffusion limit $\alpha\leq1/2$ and the reaction limit $r\Delta t\leq1$ **separately is not enough**. With $\alpha=1/2$, $r\Delta t=1$, $u_i^n=0.5$ and both neighbours equal to one:

$$
u_i^{n+1}=1.25
$$

Assume $0\leq u^n\leq1$ and $\alpha\leq1/2$. All terms are then nonnegative. The largest result occurs when both neighbours equal one, giving:

$$
1-u_i^{n+1}=(1-u_i^n)(1-2\alpha-r\Delta t\,u_i^n)
$$

This is nonnegative for every $u_i^n\in[0,1]$ exactly when:

$$
2\alpha+r\Delta t\leq1
$$

that is:

$$
\Delta t\leq\left(\frac{2D}{\Delta x^2}+r\right)^{-1}
$$

### 11.4 Data Above the Carrying Capacity

For initial data $u_0\geq0$, define $M=\max(1,\max u_0)$. The solution stays in $[0,M]$ if:

$$
\Delta t\left(\frac{2D}{\Delta x^2}+r\max(1,M-1)\right)\leq1
$$

The upper bound needs $2\alpha+r\Delta t\leq1$ and the lower bound needs $2\alpha+r\Delta t(M-1)\leq1$. For $M\leq2$ this is the condition of Section 11.3.

Negative data are excluded, since solutions can then blow up in finite time.

These are sufficient conditions, not universal necessary-and-sufficient stability limits.

---

## 12. Conservation Properties

Unlike pure diffusion, the Fisher-KPP equation does not conserve total mass.

Integrate over a periodic domain:

$$
\frac{d}{dt}\int_0^L u(x,t)\,dx
=
D\int_0^L u_{xx}\,dx
+
r\int_0^L u(1-u)\,dx
$$

The diffusion term becomes:

$$
D[u_x]_0^L=0
$$

Because of periodic boundary conditions.

Therefore:

$$
\frac{d}{dt}\int_0^L u\,dx
=
r\int_0^L u(1-u)\,dx
$$

For $0\leq u\leq1$, the right-hand side is nonnegative. Where $u>1$, the reaction removes mass.

Thus, the total population generally increases until the reaction dynamics approach saturation.

This is an important distinction from the heat equation, where the total mass is conserved under periodic boundary conditions.

---

## 13. Limiting Cases and Mathematical Checks

A well-designed numerical solver should reproduce simpler equations when parameters are chosen appropriately.

### Case 1: No Reaction

Set:

$$
r=0
$$

Then:

$$
u_t=Du_{xx}
$$

The equation reduces to the heat equation.

This provides a direct test against our existing heat solver, provided the grid, initial condition and boundary conditions match.

### Case 2: No Diffusion

Set:

$$
D=0
$$

Then:

$$
u_t=ru(1-u)
$$

This is the logistic ordinary differential equation at every spatial point.

Its exact solution is:

$$
u(x,t)=
\frac{u(x,0)e^{rt}}
{1+u(x,0)(e^{rt}-1)}
$$

For the normalised logistic equation.

This gives us an analytical reference for testing the reaction contribution.

### Case 3: Zero Reaction and Zero Diffusion

Set:

$$
D=0,\qquad r=0
$$

Then:

$$
u_t=0
$$

The solution must remain unchanged at every timestep.

This is a useful basic implementation test.

---

## 14. Analytical Travelling-Wave Behaviour

The Fisher-KPP equation has travelling-front solutions.

Introduce a travelling coordinate:

$$
z=x-ct
$$

And assume:

$$
u(x,t)=U(z)
$$

Then:

$$
u_t=-cU'
$$

And:

$$
u_{xx}=U''
$$

Substituting into the Fisher-KPP equation gives:

$$
-cU'=DU''+rU(1-U)
$$

Or:

$$
DU''+cU'+rU(1-U)=0
$$

This is an ordinary differential equation describing a travelling profile.

For the classical Fisher-KPP equation on an unbounded one-dimensional domain, the minimum travelling-front speed is:

$$
c_{\min}=2\sqrt{Dr}
$$

This result applies to the standard Fisher-KPP travelling-front setting, with a front connecting the states $u=1$ and $u=0$.

Sufficiently localised initial data, such as compactly supported data, evolve into a front moving at this minimum speed. Slowly decaying data can produce faster fronts.

It provides a useful physical reference for studying front propagation. The current periodic-domain solver has not been validated against it.

---

## 15. Why Reaction-Diffusion Matters for FoundPDE-mini

Our objective is to train a model to identify governing PDE structures from numerical trajectories.

The Fisher-KPP equation introduces a combination of terms that our earlier equations do not provide.

| PDE | Governing terms |
|---|---|
| Heat | $Du_{xx}$ |
| Advection | $-cu_x$ |
| Viscous Burgers | $-kuu_x+\nu u_{xx}$ |
| Fisher-KPP | $Du_{xx}+ru(1-u)$ |

Expanding the reaction term:

$$
ru(1-u)=ru-ru^2
$$

The equation can be written as:

$$
u_t=Du_{xx}+ru-ru^2
$$

The model must distinguish:

- A second-order spatial derivative.
- A linear reaction term.
- A nonlinear quadratic reaction term.

This gives the symbolic-discovery model a new mathematical structure to learn.

### Parameter Variation

For dataset generation, we can vary:

- $D$: diffusion coefficient.
- $r$: reaction rate.
- Initial-condition shape.
- Initial-condition width.
- Domain length.
- Spatial resolution.

The equation structure remains the same while its trajectories change.

This is useful for evaluating whether the model learns the underlying equation rather than memorising a small set of trajectories.

---

## 16. Implementation and Validation

### Solver

File: `src/pde/reaction_diffusion.py`

```python
x, t, u = solve_reaction_diffusion(
    D=0.01,
    r=1.0,
    L=1.0,
    nx=128,
    t_end=1.0,
    dt=None,
    initial_condition=None,
)
```

Output shapes: `x` is `(nx,)`, `t` is `(nt,)`, `u` is `(nt, nx)`.

- The default initial condition is $0.5+0.2\sin(2\pi x/L)$.
- Initial data must be finite and nonnegative.
- With `dt=None`, the solver uses 90% of the limit in Section 11.4, then shortens the step to end exactly at `t_end`.
- A requested `dt` above the limit raises `ValueError`.

### Tests

File: `tests/pde/test_reaction_diffusion.py`

The tests cover output structure, initial and boundary handling, the heat and logistic limits, the discrete amplification factor, bounds (including $u_0>1$), mass behaviour, timestep rejection and invalid inputs.

### Validation Notebook

File: `notebooks/reaction_diffusion_validation.ipynb`

The notebook covers the limiting cases, stability and bounds, mass balance, parameter effects, spatial and temporal refinement, and convergence of the full nonlinear equation.

Travelling-front behaviour is not yet studied.

---

## 17. Key Conclusions

1. Reaction-diffusion equations combine spatial diffusion with local reaction kinetics.
2. The general scalar form is $u_t=Du_{xx}+R(u)$.
3. The Fisher-KPP equation uses logistic growth as its reaction mechanism.
4. Its nonlinear reaction term introduces growth and saturation.
5. Explicit FTCS provides a straightforward first implementation.
6. The diffusion and reaction contributions must be bounded together, not separately, when choosing the timestep.
7. Total mass is generally not conserved because the reaction term creates or consumes the quantity.
8. The limiting cases $r=0$ and $D=0$ provide valuable validation references.
9. Fisher-KPP adds a distinct nonlinear reaction structure to the FoundPDE-mini dataset.

**The main mathematical distinction:** Diffusion determines how the field spreads spatially, whereas reaction determines how the field changes locally. Their competition produces dynamics that neither mechanism produces alone.