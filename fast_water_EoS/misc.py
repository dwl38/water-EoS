import time
import numpy as np
from contextlib import contextmanager

def elapsed_time(time_start: float, time_end: float = None) -> str:
    """Given a start time measured by `time.time()`, this function measures
    the time elapsed since and formats it nicely into a string.

    Parameters
    ----------
    time_start : float
        Time in seconds to report elapsed time from. The elapsed time is
        `time_end` minus `time_start`.
    time_end : float, optional
        Time in seconds to report elapsed time up to. If not specified,
        defaults to the current time at which this function is called.
    
    Returns
    -------
    elapsed_time : str
        The elapsed time, formatted as (hh:mm:ss) for times greater than one
        hour; or as minutes and seconds for times greater than one minute; or
        as seconds for times greater than one second; or as milliseconds for
        times smaller than one second.
    """
    time_taken = (time.time() if time_end is None else time_end) - time_start
    if time_taken > 3600:
        hours = int(time_taken / 3600)
        time_taken -= hours * 3600
        mins = int(time_taken / 60)
        time_taken -= mins * 60
        return f'(hh:mm:ss) {hours:02}:{mins:02}:{round(time_taken):02}'
    if time_taken > 60:
        mins = int(time_taken / 60)
        time_taken -= mins * 60
        return f'{mins}mins{round(time_taken):02}s'
    if time_taken > 1:
        return f'{time_taken:.3f}s'
    return f'{(1000.0 * time_taken):.1f}ms'


@contextmanager
def timed(message: str):
    """Print `message` followed by the elapsed time taken to run the contained
    `with` code block, for example:

    >>> with timed(message):
    >>>     do_stuff()

    is equivalent to:
    
    >>> time_start = time.time()
    >>> do_stuff()
    >>> print(f'{message} in {elapsed_time(time_start)}.')
    """
    time_start = time.time()
    yield
    print(f'{message} in {elapsed_time(time_start)}.')


def SI_prefix(value: float, base_unit: str) -> str:
    """Given a floating point value and a base SI unit, this function returns
    a nicely formatted string containing the value with 3 s.f. plus the most
    convenient SI prefixed unit."""
    _PREFIXES = { 0: '',   1: 'k',   2: 'M',  3: 'G',  4: 'T',  5: 'P',
                  6: 'E',  7: 'Z',   8: 'Y',  9: 'R', 10: 'Q', -1: 'm',
                 -2: 'μ', -3: 'n',  -4: 'p', -5: 'f', -6: 'a', -7: 'z',
                 -8: 'y', -9: 'r', -10: 'q'}
    exponent = int(np.floor(np.log10(abs(value))))
    super_exponent = exponent // 3
    sub_exponent = exponent % 3
    prefactor = value / (10**(3 * super_exponent))
    if sub_exponent == 0:
        return f'{prefactor:.2f} {_PREFIXES[super_exponent]}{base_unit}'
    elif sub_exponent == 1:
        return f'{prefactor:.1f} {_PREFIXES[super_exponent]}{base_unit}'
    return f'{round(prefactor)} {_PREFIXES[super_exponent]}{base_unit}'


def pos_divide(num: float, x: np.ndarray) -> np.ndarray:
    """Performs `num / x` for positive `x`, and returns zeros where `x` is
    zero or negative."""
    return np.divide(num, x, out=np.zeros_like(x), where=(x>0.0))


def geom_mean(x: np.ndarray) -> float:
    """Returns the geometric mean of the elements of `x`."""
    return float(np.exp(np.mean(np.log(np.abs(x)))))


def harm_mean(x: np.ndarray) -> float:
    """Returns the harmonic mean of the elements of `x`."""
    return float(1.0 / np.nanmean(1.0 / x))


def broadcast_and_flatten(*args):
    """Broadcasts all inputs against each other, flattens them into a 1D
    array, and casts them to float."""
    inputs = np.broadcast_arrays(*args)
    return (x.ravel().astype(float) for x in inputs)
    
