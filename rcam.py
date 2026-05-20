"""
RCAM - Research Civil Aircraft Model
Nonlinear 9-state, 5-control flight dynamics model.

State X (9):
    x1 = u   (body x-velocity, m/s)
    x2 = v   (body y-velocity, m/s)
    x3 = w   (body z-velocity, m/s)
    x4 = p   (roll rate, rad/s)
    x5 = q   (pitch rate, rad/s)
    x6 = r   (yaw rate, rad/s)
    x7 = phi    (bank,   rad)
    x8 = theta  (pitch,  rad)
    x9 = psi    (heading,rad)

Control U (5):
    u1 = aileron     (rad)   in [-25, 25] deg
    u2 = stabilizer  (rad)   in [-25, 10] deg
    u3 = rudder      (rad)   in [-30, 30] deg
    u4 = throttle 1  (rad)   in [0.5, 10] deg
    u5 = throttle 2  (rad)   in [0.5, 10] deg

Reference: GARTEUR RCAM manual + class slides "Nonlinear Model Equations".
"""

import numpy as np

# --------------------------------------------------------------------------- #
#  CONSTANT DEFINITIONS (RCAM standard)                                       #
# --------------------------------------------------------------------------- #
M       = 120000.0          # mass [kg]
G       = 9.81               # gravity [m/s^2]
RHO     = 1.225              # air density (sea level ISA) [kg/m^3]
S       = 260.0              # wing area [m^2]
ST      = 64.0               # tail area [m^2]
C_BAR   = 6.6                # mean aerodynamic chord [m]
LT      = 24.8               # tail moment arm [m]

# CG and AC positions in body frame (m)
XCG = 0.23 * C_BAR
YCG = 0.0
ZCG = 0.10 * C_BAR

XAC = 0.12 * C_BAR
YAC = 0.0
ZAC = 0.0

R_CG = np.array([XCG, YCG, ZCG])
R_AC = np.array([XAC, YAC, ZAC])


# Engine application points (standard RCAM) posicion de los motores (x,y,z)
R_APT1 = np.array([0.0, -7.94, -1.9])   # left engine
R_APT2 = np.array([0.0,  7.94, -1.9])   # right engine

# Inertia matrix (Cook / RCAM normalised form: I = m * J)
J = np.array([[ 40.07, 0.0, 2.098],
              [ 0.0,  64.00,  0.0   ],
              [2.098, 0.0, 99.92 ]])
IB     = M * J
IB_INV = np.linalg.inv(IB)

# Aerodynamic constants
ALPHA_L0 = -11.5 * np.pi / 180.0 #alfa cuanado lift es 0
N_CL     = 5.5
A3, A2, A1, A0 = -768.5, 609.2, -155.2, 15.212
DEPSDA   = 0.25                  # downwash gradient

# Saturation limits for the five controls (radians)
U_MIN = np.array([-25, -25, -30, 0.5, 0.5]) * np.pi / 180.0
U_MAX = np.array([ 25,  10,  30, 10.0, 10.0]) * np.pi / 180.0


# --------------------------------------------------------------------------- #
#  Helper - skew-symmetric form for cross product                             #
# --------------------------------------------------------------------------- #
def _cross(a, b):
    return np.cross(a, b)


# --------------------------------------------------------------------------- #
#  Main xdot function  (funcion principal del modelo dinamico del avion)                                                       #
# --------------------------------------------------------------------------- #
def xdot(X, U):
    """
    Compute time-derivative of the 9-state RCAM model.

    Parameters
    ----------
    X : array-like, shape (9,)
        State vector [u, v, w, p, q, r, phi, theta, psi].
    U : array-like, shape (5,)
        Control vector [delta_A, delta_E, delta_R, delta_th1, delta_th2].

    Returns
    -------
    X_dot : ndarray, shape (9,)
        Time derivative of the state vector.
    """
    X = np.asarray(X, dtype=float).flatten()
    U = np.asarray(U, dtype=float).flatten()

    # Unpack state
    x1, x2, x3 = X[0], X[1], X[2]      # u, v, w (body velocities)
    x4, x5, x6 = X[3], X[4], X[5]      # p, q, r (body rates)
    x7, x8, x9 = X[6], X[7], X[8]      # phi, theta, psi (Euler)

    # ----------------------------------------------------------------------- #
    # Step 1 - Control saturation                                             #
    # ----------------------------------------------------------------------- #
    U = np.clip(U, U_MIN, U_MAX)   #np.clip=limita los valores dentro de un rango permitido
    u1, u2, u3, u4, u5 = U[0], U[1], U[2], U[3], U[4]

    # ----------------------------------------------------------------------- #
    # Step 2 - Intermediate variables                                         #
    # ----------------------------------------------------------------------- #
    Va    = np.sqrt(x1**2 + x2**2 + x3**2)#true airspeed o magnitud total del avi0n
    if Va < 1e-6:
        Va = 1e-6                                  # avoid division by zero
    alpha = np.arctan2(x3, x1)                     # angle of attack
    beta  = np.arcsin(np.clip(x2 / Va, -1.0, 1.0)) # sideslip
    Q     = 0.5 * RHO * Va**2                      # dynamic pressure

    omega_be_b = np.array([x4, x5, x6])
    V_b        = np.array([x1, x2, x3])

    # ----------------------------------------------------------------------- #
    # Step 3 - Nondimensional aero force coefficients in stability frame      #
    # ----------------------------------------------------------------------- #
    # Wing-body lift
    if abs(alpha) <= 14.5 * np.pi / 180.0:
        CL_wb = N_CL * (alpha - ALPHA_L0)
    else:
        CL_wb = A3*alpha**3 + A2*alpha**2 + A1*alpha + A0 #region no lineal

    # Tail lift (with downwash and pitch-rate effect)
    epsilon = DEPSDA * (alpha - ALPHA_L0)
    alpha_t = alpha - epsilon + u2 + 1.3 * x5 * LT / Va #angulo de ataque del tail
    CL_t    = 3.1 * (ST / S) * alpha_t

    # Totals
    CL = CL_wb + CL_t
    CD = 0.13 + 0.07 * (5.5*alpha + 0.654)**2
    CY = -1.6 * beta + 0.24 * u3

    # ----------------------------------------------------------------------- #
    # Step 4 - Aerodynamic force in body frame                                #
    # ----------------------------------------------------------------------- #
    F_As = np.array([-CD * Q * S,
                      CY * Q * S,
                     -CL * Q * S])
    Cbs = np.array([[np.cos(alpha), 0.0, -np.sin(alpha)],  #matriz de rotacion
                    [0.0,           1.0,  0.0          ],
                    [np.sin(alpha), 0.0,  np.cos(alpha)]])
    F_Ab = Cbs @ F_As

    # ----------------------------------------------------------------------- #
    # Step 5 - Nondimensional aero moment coefficients about AC in body frame #
    # ----------------------------------------------------------------------- #
    eta = np.array([-1.4 * beta,
                    -0.59 - (3.1 * ST * LT / (S * C_BAR)) * (alpha - epsilon),
                    (1.0 - alpha * (180.0 / (15.0 * np.pi))) * beta])

    dCMdx = (C_BAR / Va) * np.array([
        [-11.0,                                   0.0,    5.0],
        [  0.0, -4.03 * (ST * LT**2) / (S * C_BAR**2),    0.0],
        [  1.7,                                   0.0, -11.5]])

    dCMdu = np.array([
        [-0.6,                                 0.0,  0.22],
        [ 0.0, -3.1 * (ST * LT) / (S * C_BAR),  0.0      ],
        [ 0.0,                                 0.0, -0.63]])

    CM_acb = eta + dCMdx @ omega_be_b + dCMdu @ np.array([u1, u2, u3])

    # ----------------------------------------------------------------------- #
    # Step 6 - Aero moment about AC in body frame:toma los coeficientes aerodinámicos y conviértelos en momentos físicos reales en el avión                           #
    # ----------------------------------------------------------------------- #
    M_Aacb = CM_acb * Q * S * C_BAR

    # ----------------------------------------------------------------------- #
    # Step 7 - Aero moment about CG in body frame (moment transfer)           #
    # ----------------------------------------------------------------------- #
    M_Acgb = M_Aacb + _cross(F_Ab, R_CG - R_AC)

    # ----------------------------------------------------------------------- #
    # Step 8 - Propulsion forces and moments                                  #
    # ----------------------------------------------------------------------- #
    F1 = u4 * M * G  #empuje motor izq
    F2 = u5 * M * G  #empuje motor der
    F_E1b = np.array([F1, 0.0, 0.0]) #vertor fuerza en body frame
    F_E2b = np.array([F2, 0.0, 0.0])
    F_Eb  = F_E1b + F_E2b     #fuerza total de propulsion
#vetores de posicion
    mu1 = R_APT1 - R_CG #vector desde el CG hasta el eng 1
    mu2 = R_APT2 - R_CG #vector desde el CG hasta el eng 2
    M_Ecgb = _cross(mu1, F_E1b) + _cross(mu2, F_E2b) #momento de propulsión respecto al centro de gravedad (CG)

    # ----------------------------------------------------------------------- #
    # Step 9 - Gravity in body frame                                          #
    # ----------------------------------------------------------------------- #
    F_gb = M * np.array([-G * np.sin(x8),
                          G * np.cos(x8) * np.sin(x7),
                          G * np.cos(x8) * np.cos(x7)])

    # ----------------------------------------------------------------------- #
    # Step 10 - Explicit first-order form                                     #
    # ----------------------------------------------------------------------- #
    F_b  = F_gb + F_Eb + F_Ab
    M_cg = M_Ecgb + M_Acgb

    # Translational dynamics: x1_dot, x2_dot, x3_dot
    V_dot = F_b / M - _cross(omega_be_b, V_b)

    # Rotational dynamics: x4_dot, x5_dot, x6_dot
    omega_dot = IB_INV @ (M_cg - _cross(omega_be_b, IB @ omega_be_b))

    # Euler kinematics: x7_dot, x8_dot, x9_dot
    sphi, cphi = np.sin(x7), np.cos(x7)
    cth,  sth  = np.cos(x8), np.sin(x8)
    if abs(cth) < 1e-6:
        cth = 1e-6 * np.sign(cth) if cth != 0 else 1e-6
    tth = sth / cth
    H = np.array([[1.0, sphi*tth,  cphi*tth ],
                  [0.0, cphi,     -sphi     ],
                  [0.0, sphi/cth,  cphi/cth ]])
    euler_dot = H @ omega_be_b

    X_dot = np.array([V_dot[0],     V_dot[1],     V_dot[2],
                      omega_dot[0], omega_dot[1], omega_dot[2],
                      euler_dot[0], euler_dot[1], euler_dot[2]])
    return X_dot


# --------------------------------------------------------------------------- #
#  Auxiliary helpers - integration and position tracking                      #
# --------------------------------------------------------------------------- #
def rk4_step(f, X, U, dt):
    """Classical 4th-order Runge-Kutta step for xdot(X, U)."""
    k1 = f(X,            U)
    k2 = f(X + 0.5*dt*k1, U)
    k3 = f(X + 0.5*dt*k2, U)
    k4 = f(X +     dt*k3, U)
    return X + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


def euler_step(f, X, U, dt):
    """Explicit Euler step (simpler, the task asks for discrete dt = 1 s)."""
    return X + dt * f(X, U)


def body_to_earth(V_b, phi, theta, psi):
    """Rotate a body-frame vector into the Earth (NED) frame."""
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth,  sth  = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    Ceb = np.array([
        [cth*cpsi, sphi*sth*cpsi - cphi*spsi, cphi*sth*cpsi + sphi*spsi],
        [cth*spsi, sphi*sth*spsi + cphi*cpsi, cphi*sth*spsi - sphi*cpsi],
        [-sth,     sphi*cth,                   cphi*cth                ]])
    return Ceb @ V_b

