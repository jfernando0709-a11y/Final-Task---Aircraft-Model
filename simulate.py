"""
RCAM simulation driver for Tasks 2, 3 and 4 of the Final Task.

The professor asked for a discrete reporting step dt = 1 s during 180 s, so we
sample the trajectory at 1 Hz.  Pure Euler/RK4 at dt = 1 s is too coarse for
the stiff phugoid + short-period coupling, so the simulator integrates with a
finer sub-step (dt_sub = 0.01 s) using RK4 and snapshots once per second.

Run as
    python simulate.py            # all three cases, one figure each
    python simulate.py case2      # baseline
    python simulate.py case3      # aileron pulse
    python simulate.py case4      # engine shutdown
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401  (registers 3d proj.)

from rcam import xdot, rk4_step, body_to_earth

# --------------------------------------------------------------------------- #
#  Initial conditions (SI units)                                              #
# --------------------------------------------------------------------------- #
X0 = np.array([85.0, 0.0, 0.0,
               0.0,  0.0, 0.0,
               0.0,  0.1, 0.0])
U0 = np.array([0.0, -0.1, 0.0, 0.08, 0.08])

T_FINAL = 180.0          # 3 minutes
DT_OUT  = 1.0            # reporting step requested by the task
DT_SUB  = 0.01           # internal sub-step for stability

STATE_LABELS = [
    r"$u$ [m/s]",  r"$v$ [m/s]",  r"$w$ [m/s]",
    r"$p$ [rad/s]", r"$q$ [rad/s]", r"$r$ [rad/s]",
    r"$\phi$ [rad]", r"$\theta$ [rad]", r"$\psi$ [rad]"]


# --------------------------------------------------------------------------- #
#  Generic simulation loop                                                    #
# --------------------------------------------------------------------------- #
def simulate(control_fn, X_init=X0, t_final=T_FINAL,
             dt_out=DT_OUT, dt_sub=DT_SUB):
    """
    Integrate the RCAM with the control profile `control_fn(t)`.

    Returns
    -------
    t   : (N+1,)   time samples (s)
    X   : (N+1,9)  state samples
    U   : (N+1,5)  applied control samples
    pos : (N+1,3)  Earth-frame position obtained by integrating body velocity
    """
    nsub_per_out = int(round(dt_out / dt_sub))
    n_out        = int(round(t_final / dt_out)) + 1

    t   = np.zeros(n_out)
    X   = np.zeros((n_out, 9))
    U   = np.zeros((n_out, 5))
    pos = np.zeros((n_out, 3))

    X_cur   = X_init.copy()
    pos_cur = np.zeros(3)
    t_cur   = 0.0

    X[0],  U[0],  pos[0] = X_cur, control_fn(0.0), pos_cur

    for k in range(1, n_out):
        for _ in range(nsub_per_out):
            U_now   = control_fn(t_cur)
            V_earth = body_to_earth(X_cur[:3], X_cur[6], X_cur[7], X_cur[8])
            pos_cur = pos_cur + dt_sub * V_earth
            X_cur   = rk4_step(xdot, X_cur, U_now, dt_sub)
            t_cur  += dt_sub

        t[k]   = t_cur
        X[k]   = X_cur
        U[k]   = control_fn(t_cur)
        pos[k] = pos_cur

    return t, X, U, pos


# --------------------------------------------------------------------------- #
#  Plot helpers                                                               #
# --------------------------------------------------------------------------- #
def plot_states(t, X, title, savepath=None):
    """Plot the 9 state variables as a 3x3 grid."""
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    fig.suptitle(title, fontsize=13)
    for i, ax in enumerate(axes.flat):
        ax.plot(t, X[:, i], lw=1.4)
        ax.set_ylabel(STATE_LABELS[i])
        ax.grid(alpha=0.3)
        if i >= 6:
            ax.set_xlabel("t [s]")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if savepath:
        plt.savefig(savepath, dpi=140)


def plot_trajectory_3d(pos, title, savepath=None):
    """3D Earth-frame trajectory.  NED -> (E, N, -D=altitude)."""
    east  =  pos[:, 1]
    north =  pos[:, 0]
    alt   = -pos[:, 2]
    fig = plt.figure(figsize=(8, 6))
    ax  = fig.add_subplot(111, projection="3d")
    ax.plot(east, north, alt, lw=1.6)
    ax.scatter(east[0],  north[0],  alt[0],  c="g", s=40, label="start")
    ax.scatter(east[-1], north[-1], alt[-1], c="r", s=40, label="end")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_zlabel("Altitude [m]")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=140)


def plot_controls(t, U, title, savepath=None):
    fig, axes = plt.subplots(5, 1, figsize=(9, 7), sharex=True)
    labels = [r"$\delta_A$",  r"$\delta_E$", r"$\delta_R$",
              r"$\delta_{th1}$", r"$\delta_{th2}$"]
    for i, ax in enumerate(axes):
        ax.plot(t, np.degrees(U[:, i]), lw=1.4)
        ax.set_ylabel(labels[i] + " [deg]")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("t [s]")
    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if savepath:
        plt.savefig(savepath, dpi=140)


# --------------------------------------------------------------------------- #
#  Control profiles                                                           #
# --------------------------------------------------------------------------- #
def U_constant(_t):
    return U0.copy()


def U_aileron_pulse(t):
    """+5 deg aileron between t in [30, 32] s.  Rest of u stays at u0."""
    U = U0.copy()
    if 30.0 <= t <= 32.0:
        U[0] = np.deg2rad(5.0)
    return U


def U_engine_out(t):
    """Engine 1 shuts down at t = 60 s and stays off."""
    U = U0.copy()
    if t >= 60.0:
        U[3] = np.deg2rad(0.5)   # minimum allowed setting (≈ idle)
    return U


# --------------------------------------------------------------------------- #
#  Main driver                                                                #
# --------------------------------------------------------------------------- #
CASES = {
    "case1": ("Case 1 - Baseline (constant u0)",       U_constant,      "baseline"),
    "case2": ("Case 2 - Aileron pulse +5 deg @ 30 s",  U_aileron_pulse, "aileron"),
    "case3": ("Case 3 - Engine 1 shutdown @ 60 s",     U_engine_out,    "engine_out"),
}


def run_case(key, outdir):
    title, ctrl, tag = CASES[key]
    print(f"=== {title} ===")
    t, X, U, pos = simulate(ctrl)

    plot_states(t, X, title, savepath=os.path.join(outdir, f"{tag}_states.png"))
    plot_controls(t, U, title + " - controls",
                  savepath=os.path.join(outdir, f"{tag}_controls.png"))
    plot_trajectory_3d(pos, title + " - 3D trajectory",
                       savepath=os.path.join(outdir, f"{tag}_traj3d.png"))

    Va  = np.linalg.norm(X[:, :3], axis=1)
    alt = -pos[:, 2]
    print(f"  final Va   = {Va[-1]:7.2f} m/s")
    print(f"  final alt  = {alt[-1]:7.2f} m  (started at 0)")
    print(f"  final theta= {np.degrees(X[-1, 7]):7.2f} deg")
    print(f"  final phi  = {np.degrees(X[-1, 6]):7.2f} deg")
    print(f"  final psi  = {np.degrees(X[-1, 8]):7.2f} deg")
    print()


def main():
    here  = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "figures")
    os.makedirs(outdir, exist_ok=True)

    cli_args = [a for a in sys.argv[1:] if not a.startswith("--")]
    keys = cli_args if cli_args else list(CASES.keys())
    for k in keys:
        run_case(k, outdir)

    if "--noshow" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
