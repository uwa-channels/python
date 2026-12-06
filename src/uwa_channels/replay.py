import h5py
import numpy as np
from scipy.interpolate import CubicSpline
import scipy.signal as sg
from fractions import Fraction

# Bound the temporary complex interpolation grid independently of replay duration.
_IR_BLOCK_BYTES = 4 * 1024 * 1024


def _convolve_receiver(h_hat, receiver, channel_time, signal_time, windows):
    if isinstance(h_hat, h5py.Dataset):
        taps = h_hat[:, receiver, :]
        taps = taps["real"] + 1j * taps["imag"]
    else:
        taps = h_hat["real"][:, receiver, :] + 1j * h_hat["imag"][:, receiver, :]
    if len(channel_time) == 1:
        return windows @ taps[0, ::-1]
    # CubicSpline stores four complex coefficients per snapshot interval and tap.
    complex_bytes = np.dtype(complex).itemsize
    tap_count = taps.shape[1]
    tap_step = max(1, _IR_BLOCK_BYTES // (4 * complex_bytes * len(channel_time)))
    taps = taps[:, ::-1]
    conv = np.zeros(len(windows), dtype=complex)
    for first in range(0, tap_count, tap_step):
        last = min(first + tap_step, tap_count)
        spline = CubicSpline(channel_time, taps[:, first:last], extrapolate=False)
        block_size = max(1, _IR_BLOCK_BYTES // (complex_bytes * (last - first)))
        for start in range(0, len(conv), block_size):
            block = slice(start, min(start + block_size, len(conv)))
            ir = spline(np.minimum(signal_time[block], channel_time[-1]))
            np.nan_to_num(ir, copy=False)
            conv[block] += np.einsum("tl,tl->t", ir, windows[block, first:last])
    return conv


def replay(input, fs, array_index, channel, start=None):
    """
    Simulate the replay of a passband signal through an underwater acoustic channel.

    Handles three tracking modes:
      theta_hat (phase tracking only):
        h_hat already contains drifting taps. Only phase is re-inserted
        via exp(+j*theta_hat). No delay interpolation is performed.
      phi_hat (delay tracking):
        h_hat is static. Both phase and delay drift are re-inserted.
        Delay drift: drift = phi_hat / (2*pi*fc).
      No tracking:
        Pure convolution with h_hat. Only valid for static channels.

    Parameters:
    -----------
    input : ndarray
        Real passband input signal.

    fs : float
        Sampling frequency of the input signal in Hz.

    array_index : array_like of int
        Indices of the hydrophone channels to replay through.

    channel : dict
        Dictionary containing channel characteristics. Expected keys:

        - "h_hat" : dict
            - "real" : ndarray
            - "imag" : ndarray
        - "params" : dict
            - "fs_delay", "fs_time", "fc" : float (wrapped in np.array)
        - "theta_hat" : ndarray, optional
            Phase estimates (phase tracking only, no delay compensation).
        - "phi_hat" : ndarray, optional
            Phase estimates (delay tracking: phase + delay compensation).
        - "f_resamp" : float or ndarray, optional
            Factor for additional passband resampling.  A scalar applies to
            every hydrophone; a vector holds one factor per hydrophone in the
            file, in the order of the second axis of h_hat, and is indexed by
            array_index.  Each output column is resampled by its own factor,
            and the shorter columns are zero-padded to the longest.

    start : int, optional
        Starting index for signal propagation. If None, a random point is chosen.

    Returns:
    --------
    ndarray
        Simulated replay output with dimensions (samples, array_elements).

    Revision history:
      - Apr.  1, 2025: Initial release.
      - Feb. 27, 2026: Fixed delay insertion for theta_hat vs phi_hat.
      - Jul.  7, 2026: Removed output normalization; power is now carried by
                       the CIR coefficients h_hat.
      - Oct. 27, 2026: The delay drift is reinserted relative to the starting
                       sample.  phi_hat accumulates over the whole record, and
                       its absolute value, up to hundreds of samples, shifted a
                       late replay so far that the end of the signal was cut
                       off.  The output gets extra samples sized to the
                       largest delay in the window, as in the MATLAB toolbox,
                       so the two return the same length.
      - Nov.  3, 2026: f_resamp may be a vector with one factor per
                       hydrophone in the file, indexed by array_index; a
                       scalar still applies to all of them.  Each column is
                       resampled by its own factor and the shorter ones are
                       zero-padded to the longest, as in the MATLAB toolbox.
      - Dec.  2, 2026: phi_hat is reinserted as it is, and the output is a
                       window on the result that starts a whole number of
                       samples from `start`, where the hydrophone that leads
                       arrives.  A replay from `start` now equals a replay
                       from sample 0 of the input preceded by zeros.  The
                       drift used to be taken relative to each hydrophone's
                       own value at `start`, which shifted each by a different
                       delay and lost the delay and phase between hydrophones.
                       The room at the end of the output covers the delay at
                       the time the last sample arrives.
      - Dec.  6, 2026: The whole convolution must fit in the record: a
                       `start` that does not allow it is an error, and a
                       random one is drawn from those that do.  The last
                       snapshot of h_hat is held through its interval.
                       h_hat is read one hydrophone at a time and
                       interpolated in blocks, so the memory in use does not
                       grow with the length of the replay.
    """

    # Validate inputs
    array_index = np.atleast_1d(array_index)
    validate_inputs(input, fs, array_index, channel)

    # Unpacking variables
    h_hat = channel["h_hat"]
    snapshots, _, L = _tap_shape(h_hat)
    fs_delay = channel["params"]["fs_delay"][0, 0]
    fs_time = channel["params"]["fs_time"][0, 0]
    fc = channel["params"]["fc"][0, 0]
    M = len(array_index)

    # Convert to baseband and resample the signal to fs_delay
    frac = Fraction(fs_delay / fs).limit_denominator()
    baseband = input * np.exp(-2j * np.pi * fc * np.arange(input.shape[0]) / fs)
    baseband = sg.resample_poly(baseband, frac.numerator, frac.denominator)
    T = baseband.shape[0]

    ntc = T + L - 1
    record_samples = int(np.ceil(snapshots * fs_delay / fs_time))
    last_start = record_samples - ntc
    if last_start < 0:
        raise ValueError("The convolution exceeds the channel duration.")
    if start is None:
        start = np.random.randint(last_start + 1)
    elif not isinstance(start, (int, np.integer)) or not 0 <= start <= last_start:
        raise ValueError(f"Start must be an integer from 0 to {last_start}.")

    # Room for the delay drift.  phi_hat is reinserted as it is, so a replay
    # from sample `start` gives what a replay from sample 0 gives when the
    # input is preceded by zeros.  phi_hat accumulates over the whole record,
    # and late in it the drift advances or delays the signal by up to hundreds
    # of samples, so the output is a window on that result.  It starts `lead`
    # samples before `start` (after it, when lead is negative), where the
    # hydrophone that leads arrives, among all the hydrophones in the file,
    # and it has enough extra samples to hold the largest delay.  lead is a
    # whole number, the same for every hydrophone.
    lead = 0
    buffer = 0
    if "phi_hat" in channel:
        phi_hat = channel["phi_hat"]
        to_samples = fs_delay / (2 * np.pi * fc)
        n_phi = phi_hat.shape[0]

        # The drift that counts is the one at the time the signal arrives,
        # lead samples before start, so lead is raised until it covers it.
        def arrival(n):
            row = phi_hat[int(min(max(start - n, 0), n_phi - 1)), :]
            return float(np.max(row)) * to_samples

        lead = int(np.ceil(arrival(0)))
        while arrival(lead) > lead:
            lead += 1

        # The same holds at the end: the delay that counts is the one at the
        # time the last sample arrives, inside the room, so the room is raised
        # until it covers the largest delay within it.  The output already has
        # one sample more than the convolution, so only whole samples of delay
        # need room.
        def room(b):
            earliest = min(
                _held(phi_hat, start - lead, T + L + b, receiver).min()
                for receiver in array_index
            )
            return int(np.floor(lead - earliest * to_samples))

        buffer = max(0, room(0))
        while room(buffer) > buffer:
            buffer = room(buffer)
    n_out = T + L + buffer

    # Convolution
    zero_pad = np.zeros((L - 1,))
    baseband = np.concatenate((zero_pad, baseband, zero_pad))
    output = np.zeros((n_out, M), dtype=complex)
    channel_time = np.arange(snapshots) / fs_time
    signal_time = np.arange(start, start + n_out) / fs_delay

    # Sliding windows of baseband: row t is baseband[t : t+L]. This does not
    # depend on the array element, so build it once outside the loop.
    bw = np.lib.stride_tricks.sliding_window_view(baseband, L)[:ntc]  # (ntc, L)

    for m, receiver in enumerate(array_index):
        conv = _convolve_receiver(h_hat, receiver, channel_time, signal_time, bw)
        if "phi_hat" in channel:
            # Delay tracking: phase + delay re-insertion.  The output starts
            # ceil(lead q / p) samples of fs before the input, and the carrier
            # it is shifted up with starts there too, so that much phase comes
            # off.
            n_fs = -(-lead * frac.denominator // frac.numerator)
            phase = _held(phi_hat, start, ntc, receiver) - 2 * np.pi * fc * n_fs / fs
            output[:ntc, m] = conv * np.exp(1j * phase)
            # Output sample n is lead samples before signal_time[n], so the
            # drift is read that much earlier.  Outside phi_hat, hold its
            # first or last value.
            drift = (
                _held(phi_hat, start - lead, n_out, receiver) / (2 * np.pi * fc)
                - lead / fs_delay
            )
            # Disable extrapolation (fill out-of-domain samples with 0), matching
            # interp1(..., 'spline', 0) in the MATLAB implementation.
            interp = CubicSpline(signal_time, output[:, m], extrapolate=False)(
                signal_time + drift
            )
            output[:, m] = np.nan_to_num(interp, nan=0.0)
        elif "theta_hat" in channel:
            # Phase tracking only: no delay interpolation
            theta_hat = channel["theta_hat"][start : start + ntc, receiver]
            output[:ntc, m] = conv * np.exp(1j * theta_hat)
        else:
            # No tracking: pure convolution
            output[:ntc, m] = conv

    # Resample to match the original sampling rate and upshift to fc.  The
    # window starts lead samples of fs_delay before the input, which is not
    # always a whole number of samples of fs.  Zeros in front bring it to one,
    # and the surplus is cut afterwards, so the output stays on the sampling
    # grid of the input.
    z = -lead % frac.numerator
    output = np.concatenate((np.zeros((z, M)), output))
    output = sg.resample_poly(output, frac.denominator, frac.numerator)
    output = output[z * frac.denominator // frac.numerator :]
    output = 2 * np.real(
        output * np.exp(2j * np.pi * fc * np.arange(len(output))[:, None] / fs)
    )

    # Bulk resampling, one factor per hydrophone.  f_resamp holds one factor
    # for every hydrophone in the file, or a single factor for all of them.
    # The factors differ, so the columns come out with different lengths; the
    # shorter ones are zero-padded to the longest.
    if "f_resamp" in channel:
        f_resamp = np.ravel(np.asarray(channel["f_resamp"], dtype=float))
        if f_resamp.size > 1:
            f_resamp = f_resamp[array_index]
        f_resamp = np.broadcast_to(f_resamp, (M,))
        columns = []
        for m in range(M):
            frac_resample = Fraction(float(f_resamp[m])).limit_denominator()
            columns.append(
                sg.resample_poly(
                    output[:, m], frac_resample.numerator, frac_resample.denominator
                )
            )
        output = np.zeros((max(len(c) for c in columns), M))
        for m, column in enumerate(columns):
            output[: len(column), m] = column

    return output


def _held(phi_hat, first, count, receiver):
    """phi_hat[first : first + count, receiver], holding its first or last
    value outside the record.  Reads one contiguous slice, so phi_hat may be
    an h5py dataset."""
    n_phi = phi_hat.shape[0]
    lo = int(min(max(first, 0), n_phi - 1))
    hi = int(max(lo + 1, min(first + count, n_phi)))
    segment = np.asarray(phi_hat[lo:hi, receiver])
    return segment[np.clip(np.arange(first, first + count), lo, hi - 1) - lo]


def _tap_shape(h_hat):
    return h_hat.shape if hasattr(h_hat, "shape") else h_hat["real"].shape


def validate_inputs(input, fs, array_index, channel):
    assert (
        channel["version"][0, 0] >= 1.0
    ), f"The minimum version of the channel matrix is 1.0, and you have {channel['version']:.1f}."

    assert input.ndim == 1, "input must be a 1-D array."

    # Check the hydrophone indices
    N = _tap_shape(channel["h_hat"])[1]
    array_index = np.asarray(array_index)
    assert len(np.unique(array_index)) == len(
        array_index
    ), "array_index must not contain duplicate indices."
    assert (
        array_index.min() >= 0 and array_index.max() < N
    ), f"array_index must be valid channel indices in [0, {N})."

    # Check the resampling factors
    if "f_resamp" in channel:
        validate_f_resamp(channel["f_resamp"], N)


def validate_f_resamp(f_resamp, N):
    """Raise ValueError unless f_resamp is one positive, finite factor or N."""
    f = np.asarray(f_resamp)
    if not (
        np.issubdtype(f.dtype, np.number)
        and np.isrealobj(f)
        and np.all(np.isfinite(f))
        and np.all(f > 0)
    ):
        raise ValueError("f_resamp must be positive and finite.")
    if f.size not in (1, N):
        raise ValueError(
            f"f_resamp must be a scalar or have one factor per hydrophone ({N}), "
            f"not {f.size}."
        )


# [EOF]
