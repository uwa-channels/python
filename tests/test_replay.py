import pytest
import numpy as np
import scipy.signal as sg
from scipy.interpolate import CubicSpline
from fractions import Fraction
from uwa_channels import replay
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = 1500
FS = 48e3
START = 1000


@pytest.fixture(autouse=True)
def set_random_seed():
    np.random.seed(1994)


def randsamples(population, num):
    rand_index = np.random.permutation(len(population))
    return population[rand_index[:num]]


def place_taps(L, M, delays, gains, Tmp, fs_delay):
    """Place taps with out-of-window rejection."""
    h = np.zeros((M, L), dtype=complex)
    subs = np.round((delays + 0.2 * Tmp) * fs_delay).astype(int)
    valid = (subs >= 0) & (subs < L)
    for m in range(M):
        v = valid[:, m]
        h[m, subs[v, m]] = gains[v, m]
    return h


def compensate_doppler(v_in, fs, fc, fs_delay, phi_field, start):
    """Remove Doppler using the actual phase field."""
    N = len(v_in)
    t_rx = np.arange(N) / fs
    t_phi = np.arange(len(phi_field)) / fs_delay
    t_abs = t_rx + (start - 1) / fs_delay

    phi_rx = CubicSpline(t_phi, phi_field)(t_abs)
    phi_rx -= phi_rx[0]

    dtau = -phi_rx / (2 * np.pi * fc)

    v_comp = v_in * np.exp(-1j * phi_rx)
    v_out = CubicSpline(t_rx, v_comp)(t_rx + dtau)
    return v_out


def build_channel(p):
    """Build a synthetic channel struct from test parameters."""
    # Multipath geometry
    path_delay_0 = np.concatenate(
        ([0], np.sort(randsamples(np.arange(1, p["Tmp"] * 1e3) / 1e3, p["n_path"] - 1)))
    )[:, None]

    incremental_delay = np.arange(p["M"])[None, :] * p["d"] / C
    path_delay_0 = path_delay_0 + incremental_delay
    path_delay_0 -= np.min(path_delay_0)

    path_gain = np.exp(-path_delay_0 * p["coeff"] / p["Tmp"])
    c_p = path_gain * np.exp(-1j * 2 * np.pi * p["fc"] * path_delay_0)

    # Motion model
    T_ch = p["channel_time"]
    N_time = round(T_ch * p["fs_time"])
    N_delay = round(T_ch * p["fs_delay"])

    t_snapshots = np.arange(N_time) / p["fs_time"]
    t_delay = (np.arange(1, N_delay + 1)) / p["fs_delay"]

    v_const = p["v_const"]
    v_amp = p["v_amp"]
    n_cycles = p["n_cycles"]

    # Cumulative delay at snapshot times
    dtau_snap = (v_const / C) * t_snapshots
    if n_cycles > 0:
        omega_osc = 2 * np.pi * n_cycles / T_ch
        dtau_snap -= v_amp / (C * omega_osc) * (np.cos(omega_osc * t_snapshots) - 1)

    # Cumulative phase at fs_delay rate (split into constant and sway parts)
    phi = -2 * np.pi * p["fc"] * (v_const / C) * t_delay
    phi_sin = np.zeros_like(t_delay)
    if n_cycles > 0:
        phi_sin = (
            p["fc"] * v_amp * T_ch / (C * n_cycles) * (np.cos(omega_osc * t_delay) - 1)
        )
        phi = phi + phi_sin

    # Build h_hat
    L = int(np.ceil(p["fs_delay"] * p["Tmp"] * 1.5))
    has_motion = (v_const != 0) or (v_amp != 0)

    if p["tracking"] == "theta" and has_motion:
        h_hat = np.zeros((N_time, p["M"], L), dtype=complex)
        for k in range(N_time):
            h_hat[k, :, :] = place_taps(
                L, p["M"], path_delay_0 + dtau_snap[k], c_p, p["Tmp"], p["fs_delay"]
            )
    else:
        h_hat_static = place_taps(L, p["M"], path_delay_0, c_p, p["Tmp"], p["fs_delay"])
        h_hat = np.tile(h_hat_static[None, :, :], (N_time, 1, 1))

    # Assemble channel dict
    channel = {
        "h_hat": {"real": np.real(h_hat), "imag": np.imag(h_hat)},
        "params": {
            "fs_delay": np.array([[p["fs_delay"]]]),
            "fs_time": np.array([[p["fs_time"]]]),
            "fc": np.array([[p["fc"]]]),
        },
        "version": np.array([[1.0]]),
    }

    phi_2d = np.tile(phi[:, None], (1, p["M"]))
    if p["tracking"] == "theta":
        channel["theta_hat"] = phi_2d
    elif p["tracking"] == "phi":
        channel["phi_hat"] = phi_2d

    return channel, path_delay_0, path_gain, phi, has_motion, t_snapshots, t_delay, L


# =========================================================================
#  Test parameters
# =========================================================================

PARAMS = [
    # Static
    {
        "label": "static_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 20,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 0,
        "v_amp": 0,
        "n_cycles": 0,
    },
    {
        "label": "static_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 20,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 0,
        "v_amp": 0,
        "n_cycles": 0,
    },
    # Low speed AUV (1 m/s) + mild sway
    {
        "label": "low_speed_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 20,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 1,
        "v_amp": 0.2,
        "n_cycles": 2,
    },
    {
        "label": "low_speed_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 20,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 1,
        "v_amp": 0.2,
        "n_cycles": 2,
    },
    # Moderate speed (3 m/s) + platform sway
    {
        "label": "moderate_speed_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 3,
        "v_amp": 0.5,
        "n_cycles": 3,
    },
    {
        "label": "moderate_speed_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 3,
        "v_amp": 0.5,
        "n_cycles": 3,
    },
    # High speed (5 m/s) + strong sway
    {
        "label": "high_speed_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 6,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 5,
        "v_amp": 1.0,
        "n_cycles": 4,
    },
    {
        "label": "high_speed_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 6,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 5,
        "v_amp": 1.0,
        "n_cycles": 4,
    },
    # Negative drift (closing) + sway
    {
        "label": "closing_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": -3,
        "v_amp": 0.5,
        "n_cycles": 3,
    },
    {
        "label": "closing_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 2,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": -3,
        "v_amp": 0.5,
        "n_cycles": 3,
    },
    # Pure sway, no drift
    {
        "label": "sway_only_theta",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 0,
        "v_amp": 1.5,
        "n_cycles": 5,
    },
    {
        "label": "sway_only_phi",
        "fc": 12e3,
        "fs_delay": 10e3,
        "fs_time": 100,
        "M": 3,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 0,
        "v_amp": 1.5,
        "n_cycles": 5,
    },
    # Single element, high speed
    {
        "label": "single_elem_theta",
        "fc": 12e3,
        "fs_delay": 8e3,
        "fs_time": 100,
        "M": 1,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "theta",
        "v_const": 4,
        "v_amp": 1.2,
        "n_cycles": 3,
    },
    {
        "label": "single_elem_phi",
        "fc": 12e3,
        "fs_delay": 8e3,
        "fs_time": 100,
        "M": 1,
        "n_path": 8,
        "R": 4e3,
        "Tmp": 15e-3,
        "coeff": 1.5,
        "d": 0.5,
        "channel_time": 5,
        "tracking": "phi",
        "v_const": 4,
        "v_amp": 1.2,
        "n_cycles": 3,
    },
]


@pytest.mark.parametrize("params", PARAMS, ids=[p["label"] for p in PARAMS])
def test_replay_function(params):
    p = params
    fs = FS
    start = START

    channel, path_delay_0, path_gain, phi, has_motion, t_snapshots, t_delay, L = (
        build_channel(p)
    )

    # Get phase field for compensation
    if p["tracking"] == "theta":
        phi_field = channel["theta_hat"]
    elif p["tracking"] == "phi":
        phi_field = channel["phi_hat"]
    else:
        phi_field = np.zeros((len(t_delay), p["M"]))

    # Transmit signal
    data_symbols = np.random.randint(2, size=(4095,)) * 2 - 1
    baseband = sg.resample_poly(data_symbols, int(fs / p["R"]), 1)
    passband = np.real(
        baseband * np.exp(2j * np.pi * p["fc"] * np.arange(len(baseband)) / fs)
    )
    input_signal = np.concatenate(
        (np.zeros(int(round(fs / 10))), passband, np.zeros(int(round(fs / 10))))
    )

    # Replay
    r = replay(input_signal, fs, np.arange(p["M"]), channel, start)

    # h_hat for plotting
    h_hat_complex = np.array(channel["h_hat"]["real"]) + 1j * np.array(
        channel["h_hat"]["imag"]
    )
    delay_axis = np.arange(L) / p["fs_delay"] * 1e3

    # Replay time window
    frac_rs = Fraction(p["fs_delay"] / fs).limit_denominator()
    T_baseband = len(sg.resample_poly(baseband, frac_rs.numerator, frac_rs.denominator))
    t_replay_start = (start - 1) / p["fs_delay"]
    t_replay_end = (start + T_baseband + L) / p["fs_delay"]

    # --- Figure: 2 top, 1 bottom ---
    fig = plt.figure(figsize=(12, 8))
    ax_hhat = fig.add_subplot(2, 2, 1)
    ax_speed = fig.add_subplot(2, 2, 2)
    ax_xcor = fig.add_subplot(2, 1, 2)

    # (top-left) h_hat waterfall: delay on x, time on y
    ax_hhat.imshow(
        np.abs(h_hat_complex[:, 0, :]),
        aspect="auto",
        extent=[delay_axis[0], delay_axis[-1], t_snapshots[-1], t_snapshots[0]],
        interpolation="nearest",
    )
    ax_hhat.axhline(t_replay_start, color="r", linestyle="--", linewidth=1.5)
    ax_hhat.axhline(t_replay_end, color="r", linestyle="--", linewidth=1.5)
    ax_hhat.set_xlabel("Delay [ms]")
    ax_hhat.set_ylabel("Time [s]")
    ax_hhat.set_title("|h_hat| (element 0)")

    # (top-right) Speed from phase
    dphi = np.diff(phi_field[:, 0])
    dt = 1 / p["fs_delay"]
    v_inst = -dphi / (dt * 2 * np.pi * p["fc"]) * C
    t_speed = np.arange(len(v_inst)) / p["fs_delay"]
    ax_speed.plot(t_speed, v_inst)
    # A constant speed differs from sample to sample only by rounding error
    # (~1e-12 m/s); a span of at least 1 m/s keeps the axis from zooming in.
    v_mid = (v_inst.max() + v_inst.min()) / 2
    v_half = max(0.55 * (v_inst.max() - v_inst.min()), 0.5)
    ax_speed.set_ylim(v_mid - v_half, v_mid + v_half)
    ax_speed.axvline(t_replay_start, color="r", linestyle="--", linewidth=1.5)
    ax_speed.axvline(t_replay_end, color="r", linestyle="--", linewidth=1.5)
    ax_speed.set_xlabel("Time [s]")
    ax_speed.set_ylabel("Speed [m/s]")
    ax_speed.set_title(
        "Instantaneous speed "
        + {"theta": r"(from $\theta$)", "phi": r"(from $\phi$)"}.get(
            p["tracking"], "(no tracking field)"
        )
    )
    ax_speed.grid(True)

    # (bottom) Ground truth stems + Cross-correlation
    baseband_ref = baseband
    sync_ref = None
    max_xcor = 0
    criteria = np.zeros(p["M"], dtype=bool)

    # Plot ground truth as stems first
    for m in range(p["M"]):
        ax_xcor.stem(
            path_delay_0[:, m] * 1e3,
            path_gain[:, m],
            markerfmt="o",
            basefmt=" ",
            linefmt="C%d-" % m,
            label=f"truth el {m}",
        )

    for m in range(p["M"]):
        v_m = r[:, m] * np.exp(-2j * np.pi * p["fc"] * np.arange(len(r)) / fs)

        if has_motion:
            v_m = compensate_doppler(
                v_m, fs, p["fc"], p["fs_delay"], phi_field[:, m], start
            )

        xcor = sg.correlate(v_m, baseband_ref, mode="full")
        lags = np.arange(len(xcor)) - (len(baseband_ref) - 1)

        xcor = xcor[lags > 0]
        lags = lags[lags > 0]

        sync_idx = np.argmax(np.abs(xcor))
        if m == 0:
            sync_ref = sync_idx
            max_xcor = np.max(np.abs(xcor))

        lags_shifted = lags - sync_ref
        xcor_norm = np.abs(xcor) / max_xcor

        win = (lags_shifted >= -0.2 * p["Tmp"] * fs) & (
            lags_shifted <= 1.5 * p["Tmp"] * fs
        )
        xcor_win = xcor_norm[win]
        lags_win = lags_shifted[win]

        min_gain = np.min(np.abs(path_gain[:, m])) * 0.6
        min_sep = np.min(np.diff(np.sort(path_delay_0[:, m]))) * fs * 0.7
        peaks, _ = sg.find_peaks(xcor_win, height=min_gain, distance=int(min_sep))
        peaks = peaks[: p["n_path"]]

        xaxis = lags_win / fs * 1e3
        ax_xcor.plot(xaxis, xcor_win, "--", color=f"C{m}", alpha=0.7)
        if len(peaks) > 0:
            ax_xcor.plot(
                xaxis[peaks], xcor_win[peaks], "x", color=f"C{m}", markersize=10
            )

        # Criterion: gain-weighted delay error against ground truth.
        # Weighting both sides by the TRUE path gains keeps the metric a
        # pure delay-fidelity test. Peak heights from a random binary
        # probe carry sidelobe noise of about 1/sqrt(4095) per path,
        # which is a property of the probe, not of replay; folding the
        # estimated gains into the criterion lets that noise dominate
        # for dense channels.
        n_found = len(peaks)
        if n_found == p["n_path"]:
            est_delays = np.sort(lags_win[peaks] / fs)
            true_delays = np.sort(path_delay_0[:, m])
            true_gains = path_gain[np.argsort(path_delay_0[:, m]), m]

            tol = 2e-4 * p["n_path"]
            criteria[m] = np.sum(np.abs(est_delays - true_delays) * true_gains) < tol

    ax_xcor.set_xlabel("Delay [ms]")
    ax_xcor.set_ylabel("Path gain / |Xcorr|")
    ax_xcor.set_xlim([-0.2 * p["Tmp"] * 1e3, 1.5 * p["Tmp"] * 1e3])
    ax_xcor.set_title("Ground truth + Cross-correlation")
    ax_xcor.legend(fontsize=7, ncol=2)

    result = "PASSED" if np.all(criteria) else "FAILED"
    fig.suptitle(f"{p['label']}: {result}")
    fig.tight_layout()
    plt.savefig(f"test_replay_{p['label']}.png", dpi=150)
    plt.close(fig)

    assert np.all(criteria), f"Peak delay mismatch for case: {p['label']}"


def test_replay_basic():
    """Basic smoke test: output is finite and correctly shaped."""
    fs = 96e3
    channel = {
        "h_hat": {
            "real": np.random.randn(400, 5, 100),
            "imag": np.random.randn(400, 5, 100),
        },
        "params": {
            "fs_delay": np.array([[8e3]]),
            "fs_time": np.array([[20.0]]),
            "fc": np.array([[13e3]]),
        },
        "version": np.array([[1.0]]),
    }
    input_signal = np.random.randn(1024)
    output = replay(input_signal, fs, np.arange(5), channel)

    assert output.shape[1] == 5  # all channels in h_hat
    assert output.shape[0] > 0
    assert np.isfinite(output).all()


def drift_channel(fc, fs_delay, n_time, L, rate):
    """A single-tap channel whose delay drifts at ``rate`` seconds per second,
    held as phi_hat = -2 pi fc rate t, with fs_time = 20 Hz."""
    fs_time = 20.0
    h = np.zeros((n_time, 1, L), dtype=complex)
    h[:, 0, L // 2] = 1
    t = np.arange(int(n_time / fs_time * fs_delay)) / fs_delay
    return {
        "h_hat": {"real": h.real, "imag": h.imag},
        "params": {
            "fs_delay": np.array([[fs_delay]]),
            "fs_time": np.array([[fs_time]]),
            "fc": np.array([[fc]]),
        },
        "version": np.array([[1.0]]),
        "phi_hat": (-2 * np.pi * fc * rate * t)[:, None],
    }


@pytest.mark.parametrize("rate", [2e-3, -2e-3], ids=["receding", "closing"])
def test_late_start_keeps_both_ends_of_the_signal(rate):
    """A replay late in a drifting channel must not lose either end of the input.

    phi_hat accumulates over the whole record, so late in a channel whose
    delay drifts steadily its absolute value is large.  replay reinserts the
    drift relative to the starting sample; reinserting the absolute drift
    shifted the output by all of it, which cut off the end of the signal when
    the delay grows (receding) and its beginning when it shrinks (closing).
    The delay here drifts by 2 ms per second, so 15 s in it is 30 ms, against
    1 ms of change across the 0.5 s input.  A burst at each end must survive.
    """
    fs, fc, fs_delay = 96e3, 13e3, 8e3
    channel = drift_channel(fc, fs_delay, 400, 64, rate)

    x = np.zeros(int(0.5 * fs))
    b = int(0.005 * fs)
    burst = np.cos(2 * np.pi * fc * np.arange(b) / fs)
    x[:b] = burst
    x[-b:] = burst

    early = replay(x, fs, [0], channel, start=1000)[:, 0]
    late = replay(x, fs, [0], channel, start=int(15 * fs_delay))[:, 0]

    ratio = np.sum(late**2) / np.sum(early**2)
    assert 0.9 < ratio < 1.1, (
        f"a replay 15 s in carries {ratio:.2f} of the energy of one at the "
        f"start; part of the signal was cut off"
    )
    w = int(0.05 * fs)
    head = np.sum(late[:w] ** 2) / np.sum(late**2)
    tail = np.sum(late[-w:] ** 2) / np.sum(late**2)
    assert head > 0.3, f"the burst at the start of the input is missing ({head:.2f})"
    assert tail > 0.3, f"the burst at the end of the input is missing ({tail:.2f})"


@pytest.mark.parametrize("tracked", [True, False])
def test_final_interval_and_start_bounds(tracked):
    c = drift_channel(1100, 1000, 20, 2, 0)
    if not tracked:
        del c["phi_hat"]
    x = np.cos(2 * np.pi * 1100 * np.arange(80) / 4000)
    ref = replay(x, 4000, [0], c, start=0)
    assert np.linalg.norm(ref) > 1
    np.testing.assert_allclose(replay(x, 4000, [0], c, start=979), ref, atol=1e-10)
    with pytest.raises(ValueError, match="Start"):
        replay(x, 4000, [0], c, start=980)
    full = np.tile(x, 50)[:3996]
    np.testing.assert_array_equal(
        replay(full, 4000, [0], c), replay(full, 4000, [0], c, start=0)
    )


def test_receding_terminal_burst():
    from scipy.signal import hilbert

    rate = 0.25
    c = drift_channel(1100, 1000, 40, 2, rate)
    t = np.arange(3600) / 4000
    x = np.exp(-0.5 * ((t - 0.89) / 0.002) ** 2) * np.cos(2 * np.pi * 1100 * t)
    y = replay(x, 4000, [0], c, start=0)[:, 0]
    ref = replay(np.pad(x, (0, 400)), 4000, [0], c, start=0)
    peak = np.argmax(np.abs(hilbert(y))) / 4000
    assert abs(peak - 0.89 * (1 + rate)) < 0.003
    assert abs(np.sum(y**2) / np.sum(ref**2) - 1) < 0.01


def test_output_length():
    """The output is T + L samples at fs_delay, plus room for the drift.

    T is the input length at fs_delay and L the number of taps.  With phi_hat
    or f_resamp, the output also holds the whole samples of delay the drift reaches in the
    output window, counted from the start of that window.  The MATLAB toolbox
    returns the same length.

    The window starts a whole number of samples from the start of the replay,
    at or just before the arrival.  With a delay growing at a constant rate r,
    the arrival is r * start = 2.5 samples late here, so the window starts 2
    samples late, and the delay at its end is r * (start + 1 + T + L) samples,
    2 of which the window has already taken.  A shrinking delay needs no room,
    and neither do theta_hat and no tracking.  f_resamp = 1 + r is the same
    growing delay.
    """
    fs, fc, fs_delay, L, start = 96e3, 13e3, 8e3, 64, 1250
    x = np.random.randn(int(0.5 * fs))
    T = int(np.ceil(x.size * fs_delay / fs))
    up = int(fs / fs_delay)
    rate = 2e-3

    channel = drift_channel(fc, fs_delay, 400, L, rate)
    n = replay(x, fs, [0], channel, start=start).shape[0]
    assert (
        n == (T + L + int(np.floor(rate * (start + 1 + T + L) - 2))) * up
    ), "phi_hat, growing delay"

    channel = drift_channel(fc, fs_delay, 400, L, -rate)
    assert (
        replay(x, fs, [0], channel, start=start).shape[0] == (T + L) * up
    ), "phi_hat, shrinking delay"

    channel["theta_hat"] = channel.pop("phi_hat")
    assert (
        replay(x, fs, [0], channel, start=start).shape[0] == (T + L) * up
    ), "theta_hat"

    del channel["theta_hat"]
    assert (
        replay(x, fs, [0], channel, start=start).shape[0] == (T + L) * up
    ), "no tracking"

    channel["f_resamp"] = np.array([[1 + rate]])
    n = replay(x, fs, [0], channel, start=start).shape[0]
    assert (
        n == (T + L + int(np.floor(rate * (start + 1 + T + L) - 2))) * up
    ), "f_resamp, growing delay"


def test_start_equals_leading_zeros():
    """A replay from a late start must equal one with zeros in front.

    A replay from sample `start` must equal a replay from sample 0 of the same
    input preceded by zeros, on every hydrophone, once both hydrophones are
    moved by the same whole number of samples.  phi_hat is reinserted as it
    is, and only the output window moves.  The delay of the first hydrophone
    here shrinks by 4 ms per second, so 15 s in it leads the second, which
    does not drift, by 60 ms, and by 0.24 ms less at the time it arrives than
    at the time the replay starts.  A drift taken relative to its value at the
    starting sample put the second hydrophone that 0.24 ms off.  fs is not a
    multiple of fs_delay, so the window, which starts a whole number of
    samples of fs_delay from the input, also has to land on the sampling grid
    of the input.  The input has silence at both ends so that neither replay
    cuts the ringing of the resampler.
    """
    fs, fc, fs_delay = 44.1e3, 13e3, 8e3
    channel = drift_channel(fc, fs_delay, 400, 64, -4e-3)
    for part in ("real", "imag"):
        channel["h_hat"][part] = np.repeat(channel["h_hat"][part], 2, axis=1)
    phi = channel["phi_hat"]
    channel["phi_hat"] = np.hstack((phi, np.zeros_like(phi)))
    start = int(15 * fs_delay)
    quiet = np.zeros(int(0.01 * fs))
    x = np.concatenate((quiet, np.random.randn(int(0.1 * fs)), quiet))

    late = replay(x, fs, [0, 1], channel, start=start)
    zeros = np.zeros(round(start * fs / fs_delay))
    whole = replay(np.concatenate((zeros, x)), fs, [0, 1], channel, start=0)
    whole = np.concatenate((whole, np.zeros_like(late)))
    shift = np.argmax(sg.correlate(whole[:, 0], late[:, 0], mode="valid"))
    for m in range(2):
        same = whole[shift : shift + late.shape[0], m]
        error = np.linalg.norm(late[:, m] - same) / np.linalg.norm(same)
        assert error < 1e-6, f"hydrophone {m}: relative error {error:.1e}"


MOTIONS = ["steady", "accelerating", "varying"]


def drift_of(motion, rate, t):
    """The delay drift [s] at the times ``t`` of a receiver whose delay
    changes by ``rate`` seconds per second: steadily, from rest at a constant
    acceleration that reaches that speed at 15 s, or steadily with a sway of
    2.5 ms/s twice a second."""
    if motion == "steady":
        return rate * t
    if motion == "accelerating":
        return rate * t**2 / 30
    return rate * t + 2e-4 * (1 - np.cos(4 * np.pi * t))


@pytest.mark.parametrize("motion", MOTIONS)
def test_start_equals_leading_zeros_on_array(motion):
    """The same on a whole array, and on hydrophones replayed alone.

    The same must hold on every hydrophone of an array in which each moves at
    its own speed, and a hydrophone must come out the same whichever others
    are replayed with it.  It must hold whether the speeds are steady, grow
    from rest at a constant acceleration, or sway: phi_hat accumulates over
    the record, and only a phase that is not a ramp shows whether replay
    reads it at the right time.

    The delays of the six hydrophones here change by -4 to 3 ms per second.
    15 s in, the first leads by 60 ms and the second lags by 45 ms at a
    steady or a swaying speed, and by half as much when the speeds grow from
    rest.  The window starts where the first arrives and has room for the
    second, so the replay with zeros in front must hold nothing outside it.
    The delay of the second grows throughout, so both replays make room for
    the same delay, the one at the time its last sample arrives, and must end
    at the same sample.  Hydrophones 4 and 2 neither lead nor lag the most.
    Replayed alone, and in that order, they must still take their window from
    the whole array.
    """
    fs, fc, fs_delay = 44.1e3, 13e3, 8e3
    rates = np.array([-4, 3, 0, -1, 2, -2.5]) * 1e-3
    M = rates.size
    channel = drift_channel(fc, fs_delay, 400, 64, 0)
    for part in ("real", "imag"):
        channel["h_hat"][part] = np.repeat(channel["h_hat"][part], M, axis=1)
    t = np.arange(channel["phi_hat"].shape[0])[:, None] / fs_delay
    channel["phi_hat"] = -2 * np.pi * fc * drift_of(motion, rates, t)
    start = int(15 * fs_delay)
    quiet = np.zeros(int(0.01 * fs))
    x = np.concatenate((quiet, np.random.randn(int(0.1 * fs)), quiet))

    late = replay(x, fs, np.arange(M), channel, start=start)
    zeros = np.zeros(round(start * fs / fs_delay))
    whole = replay(np.concatenate((zeros, x)), fs, np.arange(M), channel, start=0)
    last = whole.shape[0]
    whole = np.concatenate((whole, np.zeros_like(late)))
    shift = np.argmax(sg.correlate(whole[:, 0], late[:, 0], mode="valid"))
    assert shift + late.shape[0] == last, "the two replays end at different samples"
    inside = slice(shift, shift + late.shape[0])
    outside = np.delete(whole, inside, axis=0)
    for m in range(M):
        same = whole[inside, m]
        error = np.linalg.norm(late[:, m] - same) / np.linalg.norm(same)
        assert error < 1e-6, f"hydrophone {m}: relative error {error:.1e}"
        left_out = np.linalg.norm(outside[:, m]) / np.linalg.norm(same)
        assert left_out < 1e-6, f"hydrophone {m}: {left_out:.1e} outside the window"

    pick = [4, 2]
    alone = replay(x, fs, pick, channel, start=start)
    n = alone.shape[0]
    assert n < late.shape[0], "hydrophones 4 and 2 need less room than the array"
    error = np.linalg.norm(alone - late[:n][:, pick]) / np.linalg.norm(alone)
    assert error < 1e-6, f"replayed alone: relative error {error:.1e}"


@pytest.mark.parametrize("motion", MOTIONS)
@pytest.mark.parametrize("tracking", ["phi_hat", "theta_hat"])
def test_matches_the_format_equations(tracking, motion):
    """Late in a record, the output is what the format's equations give.

    Every sample of the phase and every snapshot of h_hat must be taken at
    its own instant: phi_hat[n] or theta_hat[n] at n / fs_delay, h_hat[i] at
    i / fs_time, and the first sample of the input at start / fs_delay.

    The input is three tones under a smooth window and the channel is one tap
    whose gain turns at 0.3 Hz, so the equations have a closed form.  The
    receiver closes at 4.5 m/s, then recedes at 3 m/s: steadily, from rest at
    a constant acceleration, or with a sway.  With phi_hat the output may
    start a whole number of samples from the input, and it must hold the
    whole signal.  With theta_hat it starts with the input.

    The resampling filters ripple by 0.2 % in the band, which limits the
    match.  A phase taken one sample late differs by 1.5 % or more at these
    speeds, and h_hat taken one snapshot late by 9 %.
    """
    fs, fc, fs_delay, fs_time, L = 44.1e3, 13e3, 8e3, 20.0, 64
    start = int(15 * fs_delay)
    t_start = start / fs_delay
    T_x = 0.1

    def gain(t):
        return np.exp(2j * np.pi * 0.3 * t)

    def u(s):
        tones = (
            np.exp(-2j * np.pi * 310 * s)
            + 0.7j * np.exp(2j * np.pi * 90 * s)
            - 0.5 * np.exp(2j * np.pi * 420 * s)
        )
        return ((s > 0) & (s < T_x)) * np.sin(np.pi * s / T_x) ** 2 * tones

    s = np.arange(int(T_x * fs)) / fs
    x = np.real(u(s) * np.exp(2j * np.pi * fc * s))

    for rate in (-3e-3, 2e-3):
        channel = drift_channel(fc, fs_delay, 400, L, 0)
        t = np.arange(channel.pop("phi_hat").shape[0]) / fs_delay
        channel[tracking] = (-2 * np.pi * fc * drift_of(motion, rate, t))[:, None]
        g = gain(np.arange(400) / fs_time)
        channel["h_hat"]["real"][:, 0, L // 2] = g.real
        channel["h_hat"]["imag"][:, 0, L // 2] = g.imag

        y = replay(x, fs, [0], channel, start=start)[:, 0]

        # The equations, at the times s from the first input sample, on the
        # sampling grid of the input.
        margin = int(0.1 * fs)
        s = np.arange(-margin, y.size + margin + 1) / fs
        shifted = s
        if tracking == "phi_hat":
            # What was sent at `shifted` arrives at shifted + drift: solve
            # shifted + drift(t_start + shifted) = s.  Each pass brings it
            # more than 100 times closer.
            for _ in range(5):
                shifted = s - drift_of(motion, rate, t_start + shifted)
        expected = np.real(
            gain(t_start + shifted)
            * u(shifted - L // 2 / fs_delay)
            * np.exp(2j * np.pi * fc * (s - drift_of(motion, rate, t_start + shifted)))
        )

        shift = np.argmax(sg.correlate(expected, y, mode="valid"))
        inside = slice(shift, shift + y.size)
        same = expected[inside]
        label = f"{tracking}, {motion}, {rate * 1e3:+g} ms/s"
        error = np.linalg.norm(y - same) / np.linalg.norm(same)
        assert error < 5e-3, f"{label}: relative error {error:.1e}"
        left_out = np.linalg.norm(np.delete(expected, inside)) / np.linalg.norm(same)
        assert left_out < 5e-3, f"{label}: {left_out:.1e} outside the output"
        if tracking == "theta_hat":
            assert shift == margin, f"{label}: the output does not start with the input"


@pytest.mark.parametrize("motion", MOTIONS)
@pytest.mark.parametrize("tracking", ["phi_hat", "theta_hat"])
def test_phase_follows_the_format_equations(tracking, motion):
    """Through a long signal, the phase stays within a milliradian of the
    phase that the format's equations give.

    test_matches_the_format_equations compares waveforms, and the ripple of
    the resampling filters limits it to 0.5 %.  The phase of a tone does not
    see that ripple, so it shows an index that is off by one where the
    waveform does not.  A 2 s tone at the carrier goes through one tap whose
    gain turns at 0.3 Hz, 15 s into the record, while the receiver closes at
    4.5 m/s: steadily, from rest at a constant acceleration, or with a sway.
    The phase is compared where the tone is at full amplitude.

    The phase stays within 0.3 mrad.  A phase read one sample late is off by
    6.8 mrad for each m/s of speed, 5 mrad or more here, and h_hat read one
    snapshot late by 94 mrad.
    """
    fs, fc, fs_delay, fs_time, L, rate = 44.1e3, 13e3, 8e3, 20.0, 64, -3e-3
    start = int(15 * fs_delay)
    t_start = start / fs_delay
    tau0 = L // 2 / fs_delay
    T_x = 2.0

    def gain(t):
        return np.exp(2j * np.pi * 0.3 * t)

    def u(s):
        return np.sin(np.pi / 2 * np.clip(np.minimum(s, T_x - s) / 0.05, 0, 1)) ** 2

    s = np.arange(int(T_x * fs)) / fs
    x = u(s) * np.cos(2 * np.pi * fc * s)

    channel = drift_channel(fc, fs_delay, 400, L, 0)
    t = np.arange(channel.pop("phi_hat").shape[0]) / fs_delay
    channel[tracking] = (-2 * np.pi * fc * drift_of(motion, rate, t))[:, None]
    g = gain(np.arange(400) / fs_time)
    channel["h_hat"]["real"][:, 0, L // 2] = g.real
    channel["h_hat"]["imag"][:, 0, L // 2] = g.imag

    y = replay(x, fs, [0], channel, start=start)[:, 0]

    # The equations, at the times s from the first input sample, on the
    # sampling grid of the input.
    margin = int(0.1 * fs)
    s = np.arange(-margin, y.size + margin + 1) / fs
    shifted = s
    if tracking == "phi_hat":
        # What was sent at `shifted` arrives at shifted + drift.
        for _ in range(5):
            shifted = s - drift_of(motion, rate, t_start + shifted)
    expected = (
        gain(t_start + shifted)
        * u(shifted - tau0)
        * np.exp(2j * np.pi * fc * (s - drift_of(motion, rate, t_start + shifted)))
    )

    shift = np.argmax(sg.correlate(expected.real, y, mode="valid"))
    inside = slice(shift, shift + y.size)
    turn = np.angle(sg.hilbert(y) * np.conj(expected[inside]))
    # Away from the ramps of the tone and the ends of the output.
    at = shifted[inside] - tau0
    flat = (u(at - 0.1) == 1) & (u(at + 0.1) == 1)
    assert flat.sum() > 1.5 * fs, "the tone at full amplitude is not in the output"
    worst = np.abs(turn[flat]).max()
    assert (
        worst < 1e-3
    ), f"{tracking}, {motion}: the phase is {worst * 1e3:.2f} mrad off"


@pytest.mark.parametrize("f", [1.01, 0.99])
def test_phi_hat_ramp_equals_f_resamp(f):
    """A ramp of phi_hat gives the output of f_resamp.

    phi_hat is a resampling factor that changes with time: est.m reads the
    recording at t - phi_hat(t) / (2 pi fc), so at each instant it resamples
    by 1 - phi_hat'(t) / (2 pi fc).  The ramp phi_hat = 2 pi fc (1 - f) t is
    then the constant factor f, and replay applies f_resamp = f as that ramp,
    so the two outputs are the same from any start.

    The reference for f_resamp is the output without it, resampled by f with
    resample_poly, alone and after a theta_hat and a phi_hat that wobble.  A
    2 s sweep over 3 kHz goes through three taps, from the start of the
    record, at 15 m/s in each direction.  The outputs differ from the
    reference by 0.15 %, the spline against the filter of the resampling.
    """
    fs, fc, fs_delay, L = 48e3, 12e3, 10e3, 64
    channel = drift_channel(fc, fs_delay, 100, L, 0)
    t = np.arange(channel.pop("phi_hat").shape[0]) / fs_delay
    taps = np.zeros(L, dtype=complex)
    taps[[7, 20, 39]] = [1, -0.5, 0.3j]
    channel["h_hat"]["real"][:, 0, :] = taps.real
    channel["h_hat"]["imag"][:, 0, :] = taps.imag
    s = np.arange(int(2 * fs)) / fs
    x = np.cos(2 * np.pi * ((fc - 1500) * s + 750 * s**2)) * sg.windows.hann(s.size)
    wobble = (2 * np.pi * fc * 2e-4 * np.sin(2 * np.pi * t / 1.5))[:, None]
    ratio = Fraction(f).limit_denominator(1000)

    bases = {
        "no tracking": channel,
        "theta_hat": dict(channel, theta_hat=wobble),
        "phi_hat": dict(channel, phi_hat=wobble),
    }
    for name, base in bases.items():
        bulk = dict(base, f_resamp=np.array([[f]]))
        y = replay(x, fs, [0], bulk, start=0)[:, 0]
        expected = sg.resample_poly(
            replay(x, fs, [0], base, start=0)[:, 0], ratio.numerator, ratio.denominator
        )
        n = min(y.size, expected.size)
        error = np.linalg.norm(y[:n] - expected[:n]) / np.linalg.norm(expected)
        assert error < 5e-3, f"f = {f:g}, {name}: f_resamp is {error:.1e} from f"

    bulk = dict(channel, f_resamp=np.array([[f]]))
    ramp = dict(channel, phi_hat=(2 * np.pi * fc * (1 - f) * t)[:, None])
    for start in (0, 699):
        np.testing.assert_allclose(
            replay(x, fs, [0], ramp, start=start),
            replay(x, fs, [0], bulk, start=start),
            atol=1e-9,
            err_msg=f"f = {f:g}, start = {start}: the ramp of phi_hat",
        )


def test_f_resamp_is_exact():
    """f_resamp stretches the output by its exact factor.

    f_resamp = f stretches the output by f from the start of the record: what
    the file holds at s arrives at f * s.  Through a single tap the output is
    then the input read at t / f.  The factor here is no ratio of small
    numbers, and the sweep is 25 s into the record.  MATLAB's rat(f) is
    801/800, which its output was resampled by before Dec. 10, 2026: that put
    the sweep 20 us late, a quarter of a cycle of the carrier, and the error
    was above 100 %.
    """
    fs, fc, fs_delay, fs_time, L, n_time = 48e3, 12e3, 10e3, 20.0, 8, 600
    taps = np.zeros((L, 1), dtype=complex)
    taps[0, 0] = 1
    channel = static_array_channel(taps, fs_delay, fs_time, fc, n_time, L)
    f = 1 + 1 / 800.5
    channel["f_resamp"] = np.array([[f]])

    def sweep(s):
        tone = np.cos(2 * np.pi * ((fc - 1500) * s + 750 * s**2))
        return ((s > 0) & (s < 2)) * np.sin(np.pi * s / 2) ** 2 * tone

    y = replay(sweep(np.arange(int(28 * fs)) / fs - 25), fs, [0], channel, start=0)
    expected = sweep(np.arange(y.shape[0]) / fs / f - 25)
    error = np.linalg.norm(y[:, 0] - expected) / np.linalg.norm(expected)
    assert error < 5e-3, f"f_resamp is {error:.1e} from its exact factor"


@pytest.mark.parametrize(
    "v0, a",
    [(10, 3), (10, -3), (-10, 3), (-10, -3)],
    ids=["away-faster", "away-slower", "closer-slower", "closer-faster"],
)
def test_signed_speed_and_acceleration(v0, a):
    """The output is the input read where it arrives, for all signs of motion.

    A source moves away from the receiver at v0 + a (t - t0) m/s, so its delay
    is tau(s), and what the file holds at s arrives at f (s + tau(s)) with
    f_resamp = f.  Through a single tap the output is then the input read at
    the inverse of that instant.  The replay starts t0 = 4 s into the record,
    where phi_hat is -427 to +427 samples, and the output must hold the whole
    packet, also when phi_hat is negative and the delay grows.  The factors
    are none, 1.0000015, 0.9999915 and 1 / 1.0007.  limit_denominator gives
    666668/666667 and 117646/117647 for the two near 1, which the output was
    resampled by before Dec. 10, 2026.
    """
    fs, fc, fs_delay, fs_time, L, n_time, t0 = 48e3, 12e3, 10e3, 20.0, 8, 140, 4
    taps = np.zeros((L, 1), dtype=complex)
    taps[0, 0] = 1
    channel = static_array_channel(taps, fs_delay, fs_time, fc, n_time, L)
    t = np.arange(int(n_time * fs_delay / fs_time)) / fs_delay

    def tau(s):
        return (v0 * s + a * ((s - t0) ** 2 - t0**2) / 2) / C

    def sweep(w):
        tone = np.cos(2 * np.pi * ((fc - 1500) * w + 750 * w**2))
        return ((w > 0) & (w < 2)) * np.sin(np.pi * w / 2) ** 2 * tone

    channel["phi_hat"] = (-2 * np.pi * fc * tau(t))[:, None]
    x = sweep(np.arange(int(2 * fs)) / fs)
    start = int(t0 * fs_delay)
    ratio = Fraction(fs_delay / fs).limit_denominator()

    for f in (1, 1.0000015, 0.9999915, 1 / 1.0007):
        bulk = dict(channel)
        if f != 1:
            bulk["f_resamp"] = np.array([[f]])
        y = replay(x, fs, [0], bulk, start=start)[:, 0]

        # The output starts where the packet arrives, rounded up to a whole
        # sample of fs_delay and then of fs.
        lead = int(np.ceil((t0 - f * (t0 + tau(t0))) * fs_delay))
        n_fs = -(-lead * ratio.denominator // ratio.numerator)
        u = t0 + (np.arange(y.size) - n_fs) / fs
        # Solve f (s + tau(s)) = u for w = s - t0.
        qa, qb, qc = a / (2 * C), 1 + v0 / C, t0 + tau(t0) - u / f
        expected = sweep(-2 * qc / (qb + np.sqrt(qb**2 - 4 * qa * qc)))

        label = f"v0 = {v0:+d} m/s, a = {a:+d} m/s^2, f = {f:.10g}"
        error = np.linalg.norm(y - expected) / np.linalg.norm(expected)
        assert error < 5e-3, f"{label}: the output is {error:.1e} from the arrival"
        assert u[0] <= f * (t0 + tau(t0)), f"{label}: the output starts late"
        assert u[-1] > f * (t0 + 2 + tau(t0 + 2)), f"{label}: the end is cut off"


@pytest.mark.parametrize("start", [0, int(15 * 8e3)], ids=["early", "late"])
def test_delay_and_phase_between_hydrophones(start):
    """replay must keep the delay and the phase between hydrophones, at any start.

    A constant in phi_hat is a time shift of the output by constant/(2 pi fc).
    The two hydrophones here share one tap and one drift, but the phi_hat of
    the second is larger by 2 pi fc tau, so its output leads the first by tau,
    1 ms and 1 rad of the carrier.  replay takes the drift relative to the
    starting sample; with one reference per hydrophone it removed the
    constant, and with it the delay and the phase between the two.  The
    reference is taken over every hydrophone in the file, so the first
    hydrophone replayed alone lags the second in the same way.  The drift
    lowers the tone to fc (1 - rate), which is the frequency that sets the
    phase.
    """
    fs, fc, fs_delay, rate = 96e3, 13e3, 8e3, 2e-3
    tau = 1e-3 + 1 / (2 * np.pi * fc)
    phase = np.angle(np.exp(2j * np.pi * fc * (1 - rate) * tau))
    channel = drift_channel(fc, fs_delay, 400, 64, rate)
    for part in ("real", "imag"):
        channel["h_hat"][part] = np.repeat(channel["h_hat"][part], 2, axis=1)
    phi = channel["phi_hat"]
    channel["phi_hat"] = np.hstack((phi, phi + 2 * np.pi * fc * tau))
    x = np.cos(2 * np.pi * fc * np.arange(int(0.1 * fs)) / fs)

    both = sg.hilbert(replay(x, fs, [0, 1], channel, start=start), axis=0)
    alone = sg.hilbert(replay(x, fs, [0], channel, start=start)[:, 0])
    n = min(both.shape[0], alone.shape[0])

    r = sg.correlate(np.abs(both[:, 0]), np.abs(both[:, 1]))
    lag = np.argmax(r) - (both.shape[0] - 1)
    assert abs(lag - tau * fs) <= 2, "the delay between the hydrophones is lost"
    assert (
        abs(np.angle(np.vdot(both[:, 0], both[:, 1])) - phase) < 0.02
    ), "the phase between the hydrophones is lost"
    assert (
        abs(np.angle(np.vdot(alone[:n], both[:n, 1])) - phase) < 0.02
    ), "a hydrophone replayed alone is shifted against the array"


def test_random_start_stays_in_range():
    """Without a start, replay draws one at random.

    With the input nearly as long as the channel allows, the valid starts are
    a handful of samples, so a draw past the last one reads beyond phi_hat or
    h_hat and errors, and so would one before the first.
    """
    fs, fc, fs_delay, fs_time, L = 96e3, 13e3, 8e3, 20.0, 64
    n_time = 40  # 2 s of channel
    channel = drift_channel(fc, fs_delay, n_time, L, 2e-3)
    T_max = int(n_time / fs_time * fs_delay)
    T = T_max - L - 5  # 5 valid starts
    x = np.random.randn(int(T * fs / fs_delay))
    for _ in range(200):
        assert np.isfinite(replay(x, fs, [0], channel)).all()


@pytest.mark.parametrize("nsd", [1, 2], ids=["fullBand", "halfBand"])
def test_replay_power(nsd):
    """Two checks for the array_index API and the h_hat normalization:

    1. Isolation: replaying through a single hydrophone must equal the
       corresponding column of a replay through all hydrophones (same
       start). This holds only because output normalization was removed,
       so each channel is processed independently of the selected set.
    2. Power: a channel file estimated at N_s = fs_delay/R samples per
       symbol holds a response confined to the signal band |f| <= R/2,
       and its h_hat is normalized so that the energy over the taps and
       all M hydrophones, averaged over time, is M/N_s.  A unit-power
       passband signal of bandwidth R replayed through all M hydrophones
       over the full length of the channel must then give output powers
       that sum to M.  A subset of the hydrophones need not give a
       proportional share of M, since their powers differ, and a short
       signal need not give M, since it sees only part of the fading.
    """
    fs = FS

    fc = 12e3
    R = 4e3
    fs_delay = nsd * R
    fs_time = 20
    M = 4
    n_path = 8
    Tmp = 15e-3
    coeff = 1.5
    d = 0.5
    T_ch = 5

    # Multipath geometry, with a Doppler shift on each path.  The shifts
    # move the fades of the frequency response across the band during the
    # channel, as fading does, so that a replay over the full length
    # averages them.  A static channel keeps its fades, and its output
    # power depends on where they fall.
    path_delay_0 = np.concatenate(
        ([0], np.sort(randsamples(np.arange(1, Tmp * 1e3) / 1e3, n_path - 1)))
    )[:, None]
    incremental_delay = np.arange(M)[None, :] * d / C
    path_delay_0 = path_delay_0 + incremental_delay
    path_delay_0 -= np.min(path_delay_0)
    path_gain = np.exp(-path_delay_0 * coeff / Tmp)
    c_p = path_gain * np.exp(-1j * 2 * np.pi * fc * path_delay_0)
    f_doppler = 4 * (np.random.rand(n_path, 1) - 0.5)  # within +/- 2 Hz

    L = int(np.ceil(fs_delay * Tmp * 1.5))
    N_time = round(T_ch * fs_time)
    h_hat = np.zeros((N_time, M, L), dtype=complex)
    for k in range(N_time):
        rotation = np.exp(2j * np.pi * f_doppler * k / fs_time)
        h_hat[k] = place_taps(L, M, path_delay_0, c_p * rotation, Tmp, fs_delay)

    # Confine the response to the signal band, as an estimate is.  The
    # cutoff R/2 is 1/N_s of the Nyquist frequency fs_delay/2.
    if nsd > 1:
        n_fir = 64
        h_hat = sg.lfilter(
            sg.firwin(n_fir + 1, 1 / nsd),
            1,
            np.concatenate((h_hat, np.zeros((N_time, M, n_fir))), axis=2),
            axis=2,
        )
    L = h_hat.shape[2]

    # Normalize as the channel files are: energy M/N_s
    E_avg = np.sum(np.abs(h_hat) ** 2) / N_time
    h_hat = np.sqrt(M / nsd / E_avg) * h_hat

    channel = {
        "h_hat": {"real": np.real(h_hat), "imag": np.imag(h_hat)},
        "params": {
            "fs_delay": np.array([[fs_delay]]),
            "fs_time": np.array([[fs_time]]),
            "fc": np.array([[fc]]),
        },
        "version": np.array([[1.0]]),
    }

    # Unit-power passband probe in the signal band, as long as the channel.
    # The probe is 0.9 R wide: with N_s = 1 the band fills the whole delay
    # band, and the resampler in replay attenuates its edges, which would
    # cost a probe of width R about 6% of its power.  replay needs T + L
    # samples at fs_delay after the start, and the channel holds
    # N_time / fs_time * fs_delay of them.
    B = 0.9 * R
    T_max = N_time / fs_time * fs_delay
    n_sym = int(np.floor((T_max - L - 2) / fs_delay * B))
    data_symbols = np.sign(np.random.randn(n_sym)) + 1j * np.sign(
        np.random.randn(n_sym)
    )
    ratio = Fraction(fs / B).limit_denominator(1000)
    baseband = sg.resample_poly(data_symbols, ratio.numerator, ratio.denominator)
    passband = np.real(
        baseband * np.exp(2j * np.pi * fc * np.arange(len(baseband)) / fs)
    )
    passband = passband / np.sqrt(np.mean(passband**2))

    # Replay one channel, and all channels, from the first sample
    target_ch = 2
    r_single = replay(passband, fs, [target_ch], channel, 0)
    r_all = replay(passband, fs, np.arange(M), channel, 0)

    # Check 1: isolation
    n = min(r_single.shape[0], r_all.shape[0])
    ref = r_all[:n, target_ch]
    err = np.max(np.abs(r_single[:n, 0] - ref)) / np.max(np.abs(ref))
    assert err < 1e-10, (
        f"Single-channel replay does not match column {target_ch} of the "
        f"full replay (relative err = {err:.2e})."
    )

    # Check 2: the output powers over all M hydrophones sum to M.  The
    # output energy is divided by the input length, so the tail that the
    # channel adds to the output does not lower the power.
    P = np.sum(r_all**2, axis=0) / len(passband)
    print(
        f"test_replay_power: N_s = {nsd}, sum of output powers / M = {np.sum(P) / M:.3f}"
    )
    assert abs(np.sum(P) / M - 1) < 0.05, (
        f"Output powers sum to {np.sum(P):.3f}, not M = {M}, with N_s = {nsd} "
        f"and h_hat normalized to M/N_s."
    )


# ---------------------------------------------------------------------------
# f_resamp with one factor per hydrophone (Watermark)
# ---------------------------------------------------------------------------


def static_array_channel(taps_per_element, fs_delay, fs_time, fc, n_time, L):
    """A static channel; column m of taps_per_element is element m's CIR."""
    taps = np.asarray(taps_per_element, dtype=complex)  # (L, M)
    h = np.tile(taps.T[None, :, :], (n_time, 1, 1))  # (T, M, L)
    return {
        "h_hat": {"real": h.real, "imag": h.imag},
        "params": {
            "fs_delay": np.array([[fs_delay]]),
            "fs_time": np.array([[fs_time]]),
            "fc": np.array([[fc]]),
        },
        "version": np.array([[1.0]]),
    }


def test_vector_f_resamp():
    """Each column of a vector-f_resamp replay is that element replayed alone.

    f_resamp may hold one factor per hydrophone.  Column k must then equal a
    replay through hydrophone array_index[k] alone with its factor as a
    scalar.  The output starts where the hydrophone that leads in the file
    arrives, so the replay alone starts a whole number of samples later, and
    the column is compared from there.  A vector of equal factors must give
    the same output as the scalar, and array_index must pick the factors of
    the hydrophones it selects, in its order.
    """
    fs, fc, fs_delay, fs_time, L, n_time, M = 48e3, 12e3, 10e3, 20.0, 64, 100, 3
    taps = np.zeros((L, M), dtype=complex)
    taps[9, 0] = 1
    taps[[11, 29], 1] = [0.8, 0.4j]
    taps[[7, 20, 39], 2] = [1, -0.5, 0.3j]
    channel = static_array_channel(taps, fs_delay, fs_time, fc, n_time, L)
    t = np.arange(int(n_time / fs_time * fs_delay)) / fs_delay
    channel["phi_hat"] = np.tile((-2 * np.pi * fc * 1e-4 * t)[:, None], (1, M))

    n = int(0.5 * fs)
    x = np.cos(2 * np.pi * fc * np.arange(n) / fs) * np.hanning(n)
    f_resamp = 1 / (1 + np.array([2e-3, -1e-3, 4e-3]))
    channel["f_resamp"] = f_resamp[:, None]

    for array_index in ([0, 1, 2], [2, 0]):
        r = replay(x, fs, array_index, channel, start=START)
        for k, m in enumerate(array_index):
            single = static_array_channel(
                taps[:, [m]], fs_delay, fs_time, fc, n_time, L
            )
            single["phi_hat"] = channel["phi_hat"][:, [m]]
            single["f_resamp"] = np.array([[f_resamp[m]]])
            r_m = replay(x, fs, [0], single, start=START)[:, 0]
            n = min(len(r_m), r.shape[0]) - 40
            err = min(
                np.max(np.abs(r[d : d + n, k] - r_m[:n])) for d in range(41)
            ) / np.max(np.abs(r_m))
            assert err < 1e-10, (
                f"column {k} (hydrophone {m}) of replay(..., {array_index}, ...) "
                f"differs from hydrophone {m} replayed alone with f_resamp = "
                f"{f_resamp[m]:.6f} (relative err = {err:.2e})"
            )

    # Equal factors as a row vector give the scalar result.
    channel["f_resamp"] = np.array([[f_resamp[0]]])
    r_scalar = replay(x, fs, [0, 1, 2], channel, start=START)
    channel["f_resamp"] = np.full((1, M), f_resamp[0])
    r_vector = replay(x, fs, [0, 1, 2], channel, start=START)
    assert r_vector.shape == r_scalar.shape
    assert np.max(np.abs(r_vector - r_scalar)) / np.max(np.abs(r_scalar)) < 1e-12


def burst_peaks(r):
    """Sample indices of the two burst peaks in r, one in each half of it."""
    env = np.abs(sg.hilbert(r))
    half = len(env) // 2
    return np.array([np.argmax(env[:half]), half + np.argmax(env[half:])])


def test_vector_f_resamp_shared_cir():
    """Same CIR on every hydrophone, different f_resamp: each column stretches.

    Any difference between the outputs comes from f_resamp alone.  replay
    stretches column m in time by f_resamp[m]: two events D seconds apart come
    out f_resamp[m] * D apart.  The input is two short bursts at fc, 0.4 s
    apart.  The figure shows each whole column, and the second burst with
    where it falls without f_resamp (dashed), D after the first, and how far
    f_resamp moves it.
    """
    fs, fc, fs_delay, fs_time, L, n_time, M = 48e3, 12e3, 8e3, 20.0, 64, 100, 3
    taps = np.zeros(L, dtype=complex)
    taps[[9, 17, 29]] = [1, 0.5 - 0.3j, 0.25j]
    channel = static_array_channel(
        np.tile(taps[:, None], (1, M)), fs_delay, fs_time, fc, n_time, L
    )

    b = int(2e-3 * fs)
    burst = np.cos(2 * np.pi * fc * np.arange(b) / fs) * np.hanning(b)
    x = np.zeros(int(0.5 * fs))
    n1, D = int(0.05 * fs), 0.4
    x[n1 : n1 + b] = burst
    x[n1 + int(D * fs) : n1 + int(D * fs) + b] = burst

    r0 = replay(x, fs, [0], channel, start=START)[:, 0]
    q0 = burst_peaks(r0)

    excess = np.array([1e-2, -1e-2, -3e-2])  # 1 / f_resamp - 1
    f_resamp = 1 / (1 + excess)
    channel["f_resamp"] = f_resamp[None, :]
    r = replay(x, fs, np.arange(M), channel, start=START)

    fig, axes = plt.subplots(M, 2, figsize=(14, 8))
    for m in range(M):
        q = burst_peaks(r[:, m])
        assert abs(np.diff(q)[0] - np.diff(q0)[0] * f_resamp[m]) < 2, (
            f"hydrophone {m}: the bursts are {np.diff(q)[0]} samples apart, not "
            f"f_resamp * {np.diff(q0)[0]} = {np.diff(q0)[0] * f_resamp[m]:.1f}"
        )

        env = np.abs(sg.hilbert(r[:, m]))
        env /= env.max()
        t = np.arange(len(env)) / fs

        ax = axes[m, 0]
        ax.plot(t, env, lw=0.8)
        ax.set_xlim(0, r.shape[0] / fs * 1.02)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("|r|")
        ax.grid(True)
        ax.set_title(f"Hydrophone {m}: f_resamp = 1/(1{excess[m]:+.0e})")

        ax = axes[m, 1]
        at0 = q[0] + np.diff(q0)[0]  # D after the first burst
        shift = (q[1] - at0) / fs * 1e3
        ax.plot(t * 1e3, env, lw=0.8)
        ax.axvline(at0 / fs * 1e3, color="0.5", ls="--", lw=1.5)
        ax.axvline(q[1] / fs * 1e3, color="r", lw=0.8)
        ax.plot(np.array([at0, q[1]]) / fs * 1e3, [1.05, 1.05], "r-", lw=2)
        ax.text(
            (at0 + q[1]) / 2 / fs * 1e3,
            0.85,
            f"{shift:+.2f} ms",
            color="r",
            ha="center",
            fontweight="bold",
        )
        ax.set_xlim(at0 / fs * 1e3 - 8, at0 / fs * 1e3 + 20)
        ax.set_ylim(0, 1.15)
        ax.grid(True)
        ax.set_title(f"Second burst moves by {shift:+.2f} ms")
    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [ms]")
    fig.suptitle(
        "Same CIR, different f_resamp: each column is stretched by its own "
        "factor (dashed: without f_resamp)"
    )
    fig.tight_layout()
    plt.savefig("test_replay_vector_f_resamp.png", dpi=150)
    plt.close(fig)


@pytest.mark.parametrize(
    "f_resamp", [[1.0, 1.0], [1.0, -1.0, 1.0], [1.0, np.nan, 1.0], [0.0]]
)
def test_f_resamp_checked(f_resamp):
    """A vector f_resamp needs one positive, finite factor per hydrophone."""
    channel = drift_channel(13e3, 8e3, 40, 64, 1e-4)
    channel["h_hat"] = {k: np.tile(v, (1, 3, 1)) for k, v in channel["h_hat"].items()}
    channel["phi_hat"] = np.tile(channel["phi_hat"], (1, 3))
    channel["f_resamp"] = np.array([f_resamp])
    with pytest.raises(ValueError, match="f_resamp"):
        replay(np.random.randn(int(0.1 * 96e3)), 96e3, [0], channel, start=1000)


@pytest.mark.parametrize("taps", [1, 3])
def test_blocked_replay_matches_scalar_convolution(monkeypatch, taps):
    """Linear tap trajectories have exact values between stored snapshots."""
    from importlib import import_module

    module = import_module("uwa_channels.replay")
    monkeypatch.setattr(module, "_IR_BLOCK_BYTES", 16 * taps * 7)
    fs, fc, start = 8000.0, 1300.0, 5
    x = np.random.default_rng(8).normal(size=24)
    initial = np.arange(1, 3 * taps + 1).reshape(3, taps) * (0.1 + 0.2j)
    slope = initial[:, ::-1] * (0.03 - 0.01j)
    h = initial + np.arange(30)[:, None, None] * 2 * slope
    channel = {
        "version": np.ones((1, 1)),
        "params": {
            key: np.array([[value]])
            for key, value in dict(fc=fc, fs_delay=fs, fs_time=fs / 2).items()
        },
        "h_hat": {"real": h.real, "imag": h.imag},
    }
    receivers = [2, 0]
    y = replay(x, fs, receivers, channel, start=start)
    baseband = x * np.exp(-2j * np.pi * fc * np.arange(len(x)) / fs)
    expected = np.zeros((len(x) + taps, len(receivers)))
    for t in range(len(expected)):
        for column, receiver in enumerate(receivers):
            response = initial[receiver] + (start + t) * slope[receiver]
            sample = sum(
                response[k] * baseband[t - k]
                for k in range(taps)
                if 0 <= t - k < len(x)
            )
            expected[t, column] = 2 * (sample * np.exp(2j * np.pi * fc * t / fs)).real
    np.testing.assert_allclose(y, expected, atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# [EOF]
