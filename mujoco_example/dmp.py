"""Dynamic Movement Primitive learning and planning in plain numpy.

The ROS package in this repository does not contain the DMP equations
itself: `dmp_package/scripts/functions/dmp_generation.py` sends the
demonstration to the services `learn_dmp_from_demo` and `get_dmp_plan` of
the external ROS `dmp` package (the `dmp_server` node started by
`dmp_package/launch/dmp.launch`). This module re-implements what those two
services compute so the pipeline can run without ROS:

  learn_from_demo  <-  service `learn_dmp_from_demo`
  generate_plan    <-  service `get_dmp_plan`

The model has the same content as the `computed_dmp` entries stored in
`dmp_package/movement_new.bag.yaml`: per joint a stiffness K, a damping D
and a forcing function tabulated as (f_domain, f_targets) and evaluated by
linear interpolation.

Transformation system, per joint (v is the time-scaled velocity):

    tau * v_dot = K * ((g - x) - (g - x0) * s + s * f(t / tau)) - D * v
    tau * x_dot = v
    s = exp(-alpha * t / tau),  alpha = -log(0.01)
"""
import numpy as np

ALPHA = -np.log(0.01)        # phase has decayed to 1 % at t = tau
MAX_PLAN_LENGTH = 1000       # points; same cap as the ROS dmp package


def calc_phase(t, tau):
    return np.exp(-(ALPHA / tau) * t)


def learn_from_demo(traj, dt, k_gain, d_gain):
    """Learn one DMP per column of `traj`.

    traj : (n_points, n_dims) demonstrated positions, sampled every `dt`.
    Returns a dict with tau, the gains, f_domain (n_points,) and
    f_targets (n_points, n_dims).
    """
    x = np.asarray(traj, dtype=float)
    n = x.shape[0]
    times = dt * np.arange(n)
    tau = times[-1]
    x_0 = x[0]
    goal = x[-1]

    # Backward differences, first sample set to zero.
    v = np.zeros_like(x)
    v[1:] = (x[1:] - x[:-1]) / dt
    v_dot = np.zeros_like(x)
    v_dot[1:] = (v[1:] - v[:-1]) / dt

    phase = calc_phase(times, tau)[:, None]
    f_targets = ((tau * tau * v_dot + d_gain * tau * v) / k_gain
                 - (goal - x) + (goal - x_0) * phase)
    f_targets /= phase       # the phase is multiplied back in at plan time
    return {"tau": tau, "k_gain": float(k_gain), "d_gain": float(d_gain),
            "f_domain": times / tau, "f_targets": f_targets}


def generate_plan(model, x_0, goal, tau=None, dt=0.05, integrate_iter=1,
                  goal_thresh=0.01, x_dot_0=None):
    """Integrate the DMP from x_0 towards goal.

    Runs for at least `tau` seconds and then until every joint is within
    `goal_thresh` of the goal, or MAX_PLAN_LENGTH points are produced.
    Returns (times, positions, velocities, at_goal).
    """
    x_0 = np.asarray(x_0, dtype=float)
    goal = np.asarray(goal, dtype=float)
    tau = model["tau"] if tau is None else tau
    k_gain, d_gain = model["k_gain"], model["d_gain"]
    f_domain, f_targets = model["f_domain"], model["f_targets"]
    n_dims = x_0.size

    x = x_0.copy()
    v = np.zeros(n_dims) if x_dot_0 is None else tau * np.asarray(x_dot_0, float)
    times, xs, x_dots = [0.0], [x.copy()], [v / tau]
    sub_dt = dt / integrate_iter
    t = 0.0
    at_goal = False
    while t < tau or (not at_goal and len(xs) < MAX_PLAN_LENGTH):
        scaled_t = t / tau
        for it in range(integrate_iter):
            s = calc_phase(t + sub_dt * it, tau)
            if scaled_t >= 1.0:
                f_eval = np.zeros(n_dims)
            else:
                f_eval = s * np.array([np.interp(scaled_t, f_domain, f_targets[:, d])
                                       for d in range(n_dims)])
            v_dot = (k_gain * ((goal - x) - (goal - x_0) * s + f_eval)
                     - d_gain * v) / tau
            x_dot = v / tau
            v = v + v_dot * sub_dt
            x = x + x_dot * sub_dt
        t += dt
        times.append(t)
        xs.append(x.copy())
        x_dots.append(v / tau)
        if t >= tau:
            at_goal = bool(np.all(np.abs(x - goal) <= goal_thresh))
    return np.array(times), np.array(xs), np.array(x_dots), at_goal
