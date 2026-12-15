# TARGET-CORE-NUMERICS
"""Numerical core for the coupled-Duffing revision dataset notebook."""
import numpy as np
from numba import njit
from scipy.signal import find_peaks, periodogram

PARAM_NAMES = ['delta', 'alpha1', 'beta1', 'alpha2', 'beta2', 'k', 'gamma', 'omega']
STATE_NAMES = ['x1', 'v1', 'x2', 'v2']
CLASS_NAMES = {0: 'Regular', 1: 'Chaotic', 2: 'Hyperchaotic'}
FEATURE_NAMES = [
    'mean_x1', 'std_x1', 'mean_x2', 'std_x2', 'range_x1', 'range_x2',
    'peak_count_x1', 'peak_count_x2', 'peak_height_std_x1', 'peak_height_std_x2',
    'spread_product_x1_v1', 'spread_product_x2_v2',
    'pearson_x1_v1', 'pearson_x2_v2', 'pearson_x1_x2',
    'mean_square_centered_x1', 'spectral_entropy_x1', 'spectral_entropy_x2',
]


@njit(cache=False)
def state_rhs(t, x, p):
    d, a1, b1, a2, b2, k, g, w = p
    out = np.empty(4)
    out[0] = x[1]
    out[1] = -d*x[1] + a1*x[0] - b1*x[0]**3 + k*(x[2]-x[0]) + g*np.cos(w*t)
    out[2] = x[3]
    out[3] = -d*x[3] - a2*x[2] - b2*x[2]**3 - k*(x[2]-x[0])
    return out


@njit(cache=False)
def state_jacobian(x, p):
    d, a1, b1, a2, b2, k, g, w = p
    out = np.zeros((4, 4))
    out[0, 1] = 1.
    out[1, 0] = a1-k-3*b1*x[0]**2
    out[1, 1] = -d
    out[1, 2] = k
    out[2, 3] = 1.
    out[3, 0] = k
    out[3, 2] = -a2-k-3*b2*x[2]**2
    out[3, 3] = -d
    return out


@njit(cache=False)
def augmented_rhs(t, z, p):
    # The 16 tangent entries are a row-major 4 x 4 matrix.
    d, a1, b1, a2, b2, k, g, w = p
    out = np.empty(20)
    out[:4] = state_rhs(t, z[:4], p)
    c1 = a1-k-3*b1*z[0]**2
    c2 = -a2-k-3*b2*z[2]**2
    for j in range(4):
        q0, q1, q2, q3 = z[4+j], z[8+j], z[12+j], z[16+j]
        out[4+j] = q1
        out[8+j] = c1*q0-d*q1+k*q2
        out[12+j] = q3
        out[16+j] = k*q0+c2*q2-d*q3
    return out


@njit(cache=False)
def advance_block(x, q, p, t0, h, nsteps, qr_steps, save_steps, dense_steps, state_bound):
    """RK4 of state AND variational equations, with QR every qr_steps.

    All requested durations must be integer multiples of h, and nsteps must
    be divisible by qr_steps, save_steps and dense_steps. A nonzero return
    code rejects a block; partial arrays from that block are not committed.
    """
    z = np.empty(20)
    z[:4] = x
    z[4:] = q.ravel()
    logs = np.zeros(4)
    coarse = np.empty((nsteps//save_steps, 4))
    dense = np.empty((nsteps//dense_steps, 4))
    ci, di = 0, 0
    for n in range(nsteps):
        t = t0+n*h
        a = augmented_rhs(t, z, p)
        b = augmented_rhs(t+h/2, z+h*a/2, p)
        c = augmented_rhs(t+h/2, z+h*b/2, p)
        e = augmented_rhs(t+h, z+h*c, p)
        z = z+h*(a+2*b+2*c+e)/6
        for j in range(20):
            if not np.isfinite(z[j]):
                return z[:4], q, logs, coarse, dense, 1
        for j in range(4):
            if abs(z[j]) > state_bound:
                return z[:4], q, logs, coarse, dense, 2
        if (n+1) % qr_steps == 0:
            qq, rr = np.linalg.qr(z[4:].copy().reshape((4, 4)))
            for j in range(4):
                mag = abs(rr[j, j])
                if mag < 1e-200 or not np.isfinite(mag):
                    return z[:4], q, logs, coarse, dense, 3
                logs[j] += np.log(mag)
            q = qq
            z[4:] = q.ravel()
        if (n+1) % save_steps == 0:
            coarse[ci] = z[:4]
            ci += 1
        if (n+1) % dense_steps == 0:
            dense[di] = z[:4]
            di += 1
    return z[:4].copy(), q.copy(), logs, coarse, dense, 0


def integer_ratio(a, b):
    value = int(round(a/b))
    if value < 1 or not np.isclose(value*b, a, rtol=0, atol=1e-9):
        raise ValueError(f'{a} must be a positive integer multiple of {b}.')
    return value


def spectrum_diagnostics(block_logs, block_time, delta, settings):
    """Conservative empirical diagnostics; error_band is NOT a confidence interval.

    Compare full vs late-half estimates and four consecutive quarters.
    Column order is kept fixed before applying one common sorting permutation.
    Near a threshold, the result stays ambiguous rather than forcing a label.
    """
    a = np.asarray(block_logs, dtype=float)
    duration = len(a)*block_time
    full = a.sum(axis=0)/duration
    order = np.argsort(full)[::-1]
    full = full[order]
    halves = np.array_split(a, 2)
    early = halves[0].sum(axis=0)/(len(halves[0])*block_time)
    late = halves[1].sum(axis=0)/(len(halves[1])*block_time) if len(halves[1]) else early
    early, late = early[order], late[order]
    if len(a) >= 8:
        quarters = np.array([x.mean(axis=0)/block_time for x in np.array_split(a, 4)])[:, order]
        quarter_error = 2*np.std(quarters, axis=0, ddof=1)/np.sqrt(4.)
    else:
        quarters = np.empty((0, 4))
        quarter_error = np.full(4, np.inf)
    drift = np.maximum(abs(full-late), abs(early-late)/2)
    band = np.maximum(drift, quarter_error)
    lower = np.minimum(full, late)-band
    upper = np.maximum(full, late)+band
    tol = settings['convergence_atol']+settings['convergence_rtol']*np.maximum(abs(full), abs(late))
    converged = bool(duration >= settings['min_le_time'] and np.all(band <= tol))
    eps = settings['positive_tol']
    # Classes are operational at the stated finite-time resolution epsilon.
    # In particular, Regular means "no resolved positive LE at this tolerance".
    if upper[0] < eps:
        candidate = 0
    elif lower[0] > eps and upper[1] < eps:
        candidate = 1
    elif lower[1] > eps:
        candidate = 2
    else:
        candidate = -1
    trace_error = float(abs(full.sum()+2*delta))
    trace_ok = bool(trace_error <= settings['trace_tol'])
    return dict(les=full, late_les=late, lower=lower, upper=upper,
                error_band=band, quarters=quarters, converged=converged,
                candidate=int(candidate), trace_error=trace_error, trace_ok=trace_ok,
                le_time=float(duration), column_order=order)


def safe_pearson(a, b):
    # Zero variance makes Pearson undefined. Use a documented zero convention,
    # rather than leaking NaNs into the classifier.
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1., 1.))


def spectral_entropy(x, dt):
    # A rectangular periodogram of a mean-removed series; DC is excluded.
    _, power = periodogram(x, fs=1/dt, window='boxcar', detrend='constant', scaling='spectrum')
    power = np.maximum(power[1:], 0.)
    total = power.sum()
    if len(power) <= 1 or total < 1e-24:
        return 0.
    probs = power/total
    probs = probs[probs > 0]
    return float(np.clip(-np.sum(probs*np.log(probs))/np.log(len(power)), 0., 1.))


def extract_features(sequence, dt):
    if sequence.ndim != 2 or sequence.shape[1] != 4 or not np.all(np.isfinite(sequence)):
        raise ValueError('Feature input must be a finite (T,4) array.')
    x1, v1, x2, v2 = sequence.T
    s1, s2 = np.std(x1), np.std(x2)
    def peaks(x):
        if np.std(x) < 1e-12:
            return np.empty(0, dtype=int)
        return find_peaks(x, prominence=.1*np.std(x), distance=max(1, int(round(.2/dt))))[0]
    p1, p2 = peaks(x1), peaks(x2)
    f = np.array([
        np.mean(x1), s1, np.mean(x2), s2, np.ptp(x1), np.ptp(x2), len(p1), len(p2),
        np.std(x1[p1]) if len(p1)>1 else 0., np.std(x2[p2]) if len(p2)>1 else 0.,
        s1*np.std(v1), s2*np.std(v2), safe_pearson(x1,v1), safe_pearson(x2,v2),
        safe_pearson(x1,x2), np.mean((x1-np.mean(x1))**2),
        spectral_entropy(x1,dt), spectral_entropy(x2,dt),
    ], dtype=np.float64)
    if not np.all(np.isfinite(f)):
        raise ValueError('Nonfinite handcrafted features.')
    return f

