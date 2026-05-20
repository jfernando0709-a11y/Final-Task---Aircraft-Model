"""
Task 4b/c/d/e - Particle-Swarm trim of the RCAM.

Goal: find the equilibrium point of the nonlinear model for
      steady, straight-and-level, trimmed flight at
          Va  = 78 m/s
          psi = 45 deg (heading to the NE)

For steady, straight, wings-level flight with no sideslip we enforce a priori:

    phi  = 0     (wings level - no bank)
    beta = 0     (no sideslip - rudder coordinates the airflow)
    psi  = pi/4  (fixed - heading NE)
    gamma = 0    (flight-path angle: level flight)
    p = q = r = 0

Under those constraints the only kinematic unknown is alpha, since beta = 0
implies v = 0 and gamma = 0 implies theta = alpha.  The remaining unknowns
are the four control inputs (we use symmetric throttle u4 = u5 = u_th).

PSO design variables (5):
    [alpha,  u1 (ail),  u2 (stab),  u3 (rud),  u_th (both throttles)]

Cost function:
    Sum of the squared time-derivatives of the state at the candidate trim.
    Translational accelerations are heavier weighted than angular ones,
    because at trim the body accelerations are the dominant residual signal.
    Out-of-saturation candidates are penalised so the swarm stays in bounds.
"""

import numpy as np
from rcam import xdot, U_MIN, U_MAX

# --------------------------------------------------------------------------- #
#  Trim setup                                                                 #
# --------------------------------------------------------------------------- #
VA_TRIM  = 78.0                       # required airspeed [m/s]
PSI_TRIM = np.deg2rad(45.0)           # heading: north-east

#                       alpha       u1          u2          u3        u_th
LB = np.array([np.deg2rad(-10),  U_MIN[0],  U_MIN[1],  U_MIN[2],  U_MIN[3]])
UB = np.array([np.deg2rad( 14),  U_MAX[0],  U_MAX[1],  U_MAX[2],  U_MAX[3]])


def particle_to_XU(p):
    """Translate a PSO particle into (X, U) for evaluation."""
    alpha, u1, u2, u3, u_th = p
    # Wings-level, beta = 0, gamma = 0  =>  theta = alpha,  v = 0
    u_body =  VA_TRIM * np.cos(alpha)
    v_body =  0.0
    w_body =  VA_TRIM * np.sin(alpha)

    X = np.array([u_body, v_body, w_body,
                  0.0,    0.0,    0.0,           # p, q, r = 0
                  0.0,    alpha,  PSI_TRIM])     # phi = 0, theta = alpha, psi = pi/4
    U = np.array([u1, u2, u3, u_th, u_th])
    return X, U


def cost(p):
    """Cost = weighted sum-of-squares of state derivatives at candidate trim."""
    X, U = particle_to_XU(p)
    Xd   = xdot(X, U)

    # Translational residuals: u_dot, v_dot, w_dot  (units of m/s^2)
    trans = Xd[0]**2 + Xd[1]**2 + Xd[2]**2
    # Rotational residuals: p_dot, q_dot, r_dot     (units of rad/s^2)
    rot   = Xd[3]**2 + Xd[4]**2 + Xd[5]**2
    # Euler-angle rates would be exactly zero with p=q=r=0, so they
    # are not part of the cost.  They are checked a posteriori.

    return trans + 100.0 * rot


# --------------------------------------------------------------------------- #
#  Particle-Swarm Optimiser                                                   #
# --------------------------------------------------------------------------- #
def pso(cost_fn, lb, ub,
        n_particles=60, n_iter=300,
        w_max=0.9, w_min=0.4, c1=1.6, c2=1.6,
        seed=0, verbose=True):
    """
    Minimal PSO with linear inertia decay.  Returns the best particle and
    its cost, plus the history of the best cost per iteration.

    Reference: Kennedy & Eberhart (1995), with Shi & Eberhart inertia tweak.
    """
    rng     = np.random.default_rng(seed)
    n_dim   = len(lb)
    X       = rng.uniform(lb, ub, size=(n_particles, n_dim))
    V       = rng.uniform(-(ub - lb), (ub - lb), size=(n_particles, n_dim)) * 0.1
    pbest   = X.copy()
    pcost   = np.array([cost_fn(p) for p in X])
    gbest_i = np.argmin(pcost)
    gbest   = pbest[gbest_i].copy()
    gcost   = pcost[gbest_i]

    history = [gcost]

    for it in range(n_iter):
        w = w_max - (w_max - w_min) * (it / max(1, n_iter - 1))

        r1 = rng.random((n_particles, n_dim))
        r2 = rng.random((n_particles, n_dim))
        V  = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        # Clamp velocities to the search box span to avoid explosion
        Vmax = 0.5 * (ub - lb)
        V    = np.clip(V, -Vmax, Vmax)
        X    = X + V
        # Reflect particles back inside the box
        X    = np.clip(X, lb, ub)

        new_cost = np.array([cost_fn(p) for p in X])
        improved = new_cost < pcost
        pbest[improved] = X[improved]
        pcost[improved] = new_cost[improved]

        idx = np.argmin(pcost)
        if pcost[idx] < gcost:
            gcost = pcost[idx]
            gbest = pbest[idx].copy()

        history.append(gcost)
        if verbose and (it % 25 == 0 or it == n_iter - 1):
            print(f"  iter {it:4d}   J = {gcost:.6e}")

    return gbest, gcost, np.array(history)


# --------------------------------------------------------------------------- #
#  Main                                                                       #
# --------------------------------------------------------------------------- #
def main():
    print("PSO trim - Va = 78 m/s, psi = 45 deg, level wings, no sideslip")
    print("Search bounds (lower / upper):")
    print(f"  alpha [deg]: {np.degrees(LB[0]):+6.2f}   {np.degrees(UB[0]):+6.2f}")
    print(f"  u1    [deg]: {np.degrees(LB[1]):+6.2f}   {np.degrees(UB[1]):+6.2f}")
    print(f"  u2    [deg]: {np.degrees(LB[2]):+6.2f}   {np.degrees(UB[2]):+6.2f}")
    print(f"  u3    [deg]: {np.degrees(LB[3]):+6.2f}   {np.degrees(UB[3]):+6.2f}")
    print(f"  u_th  [deg]: {np.degrees(LB[4]):+6.2f}   {np.degrees(UB[4]):+6.2f}")
    print()

    best, J, history = pso(cost, LB, UB)
    X_trim, U_trim = particle_to_XU(best)
    Xd = xdot(X_trim, U_trim)

    print("\n=== PSO trim solution ===")
    print(f"  cost J            = {J:.6e}")
    print(f"  alpha             = {np.degrees(best[0]):+8.4f} deg")
    print(f"  aileron  u1       = {np.degrees(best[1]):+8.4f} deg")
    print(f"  stabilizer u2     = {np.degrees(best[2]):+8.4f} deg")
    print(f"  rudder   u3       = {np.degrees(best[3]):+8.4f} deg")
    print(f"  throttle u4 = u5  = {np.degrees(best[4]):+8.4f} deg")
    print()
    print("Trim state X*:")
    names = ["u","v","w","p","q","r","phi","theta","psi"]
    for n, v in zip(names, X_trim):
        unit = "m/s" if n in ("u","v","w") else ("rad" if n in ("phi","theta","psi") else "rad/s")
        print(f"  {n:>5} = {v:+10.5f} {unit}")
    print()
    print("Residual X_dot at trim (must be ~0):")
    for n, v in zip(names, Xd):
        print(f"  {n+'_dot':>9} = {v:+.3e}")

    # Quick plot of convergence
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9,5))
        ax.semilogy(history,
            linewidth=2,
            label="Best particle cost")
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Cost Function J", fontsize=12)

        ax.set_title("PSO Optimization Convergence",
             fontsize=14,
             fontweight='bold')
        ax.grid(True, which="both", linestyle='--', alpha=0.5)
        ax.legend()

        # Mostrar valor final
        ax.text(len(history)*0.65,
                history[-1]*5,
                f"Final Cost = {history[-1]:.2e}",
                fontsize=11,
                bbox=dict(facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.show()
        
        fig.tight_layout()
        import os
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
        os.makedirs(outdir, exist_ok=True)
        fig.savefig(os.path.join(outdir, "pso_convergence.png"), dpi=140)
        print(f"\nSaved figures/pso_convergence.png")
    except ImportError:
        pass

    return best, X_trim, U_trim


if __name__ == "__main__":
    main()
