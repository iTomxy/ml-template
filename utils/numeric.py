import math, io
import numpy as np
import torch
import torch.distributed as dist


class Record:
    """record (scalar) performance"""

    def __init__(self):
        self._best = {}
        self.prefer = {}  # {0: small, 1: big}
        self.seq = {}

    def best(self, key=None):
        """if `key` given, return the best value of that key (in number)
        else, return best records of all key (in string)
        """
        if key is not None:
            assert key in self._best
            return self._best[key]
        else:
            s = ""
            for k in self._best:
                v = self._best[k]
                if v != math.inf and v != - math.inf:
                    s += "{}: {}\n".format(k, v)
            return s

    def new(self, key=None):
        """if `key` given, return the newest value of that key (in number)
        else, return newest records of all key (in string)
        """
        if key is not None:
            assert key in self.seq
            return self.seq[key][-1]
        else:
            s = ""
            for k in self.seq:
                if len(self.seq[k]) > 0:
                    s += "{}: {}\n".format(k, self.seq[k][-1])
            return s

    def add_big(self, *args):
        for k in args:
            assert k not in self._best
            self._best[k] = - math.inf
            self.prefer[k] = 1
            self.seq[k] = []

    def add_small(self, *args):
        for k in args:
            assert k not in self._best
            self._best[k] = math.inf
            self.prefer[k] = 0
            self.seq[k] = []

    def update(self, key, value):
        _cmp = min if (0 == self.prefer[key]) else max
        self._best[key] = _cmp(self._best[key], value)
        self.seq[key].append(value)

    def near_mean(self, key, window=7):
        """mean of the nearest several records
        to recognize plateau & stop training
        """
        assert (window > 0) and (key in self.seq)
        if 0 == len(self.seq[key]):
            # print("Record: near_mean: not records yet")
            return None
        _list = self.seq[key][-window:]
        return sum(_list) / len(_list)


class MeanValue:
    """ref: torchnet.meter.AverageValueMeter
    mean(X) = sum_i { X_i } / n
    var(X) = sum_i { [X_i - mean(X)]^2 } / (n - 1)
           = sum_i { X_i^2 - 2 * mean(X) * X_i + mean(X)^2 } / (n - 1)
    """

    def __init__(self):
        self.reset()

    def add(self, value, n=1):
        self.val = value
        self.sum += value
        self.var += value * value
        self.n += n

        if 0 == self.n:
            self.mean, self.std = math.nan, math.nan
        elif 1 == self.n:
            self.mean, self.std = self.sum, math.inf
            self.mean_old = self.mean
            self.m_s = 0.0
        else:
            self.mean = self.mean_old + (value - n * self.mean_old) / float(self.n)
            self.m_s += (value - self.mean_old) * (value - self.mean)
            self.mean_old = self.mean
            self.std = math.sqrt(self.m_s / (self.n - 1.0))

    def value(self, prec=None):
        if isinstance(prec, int):
            return round(self.mean, prec), round(self.std, prec)
        return self.mean, self.std

    def reset(self):
        self.n = 0
        self.sum = 0.0
        self.var = 0.0
        self.val = 0.0
        self.mean = math.nan
        self.mean_old = 0.0
        self.m_s = 0.0
        self.std = math.nan

    def all_reduce(self):
        """Reduce statistics across all processes in distributed training.

        Returns:
            MeanValue: A new MeanValue object with reduced statistics from all processes.
                       Returns self if not in distributed mode.
        """
        if not dist.is_available() or not dist.is_initialized():
            return self

        # Reduce sum, var, and n across all processes
        stats_tensor = torch.tensor([self.sum, self.var, self.n], dtype=torch.float32).cuda()
        dist.all_reduce(stats_tensor)

        # Create a new MeanValue object with reduced statistics
        reduced = MeanValue()
        reduced.sum = stats_tensor[0].item()
        reduced.var = stats_tensor[1].item()
        reduced.n = int(stats_tensor[2].item())

        # Recompute mean and std from reduced values
        if reduced.n == 0:
            reduced.mean = math.nan
            reduced.std = math.nan
        elif reduced.n == 1:
            reduced.mean = reduced.sum
            reduced.std = math.inf
            reduced.mean_old = reduced.mean
            reduced.m_s = 0.0
        else:
            reduced.mean = reduced.sum / reduced.n
            # var(X) = E[X^2] - E[X]^2
            variance = (reduced.var / reduced.n) - (reduced.mean ** 2)
            # std = sqrt(var * n / (n-1)) for sample std
            reduced.std = math.sqrt(max(0, variance * reduced.n / (reduced.n - 1)))
            reduced.mean_old = reduced.mean
            # Note: m_s is not reconstructible from sum/var/n alone, but it's only
            # used for incremental updates, which won't happen after reduction
            reduced.m_s = 0.0

        reduced.val = self.val  # Keep the last value (though it's process-specific)
        return reduced


def calc_stat(lst, percentages=[], prec=None, scale=None):
    """list of statistics: median, mean, standard error, min, max, percentiles
    It can be useful when you want to know these statistics of a list and
    dump them in a json log/string.
    Input:
        lst: list of number
        percentages: List[float] = [], what percentiles (quantile) to cauculate
        prec: int|None = None, round to which decimal place if it is an int
        scale: int|float|None = None, scale the elements in `lst` if it is an int or float
            Use it when `lst` contains normalised number (i.e. in [0, 1]) and you want to
            present them in percentage (i.e. 0.xyz -> xy.z%)
    """
    if isinstance(scale, (int, float)):
        lst = list(map(lambda x: scale * x, lst))

    if not np.isfinite(np.asarray(lst, dtype=float)).any():
        # empty, or every entry is NaN: numpy would warn and return NaN anyway,
        # so answer with the same shape of dict quietly
        keys = ["min", "max", "mean", "std", "median"]
        # same clamping as the normal path below, so the keys match
        keys += ["p_{}".format(max(1e-7, min(p, 100 - 1e-7))) for p in percentages]
        return {k: math.nan for k in keys}

    ret = {
        "min": float(np.nanmin(lst)),
        "max": float(np.nanmax(lst)),
        "mean": float(np.nanmean(lst)),
        "std": float(np.nanstd(lst)),
        "median": float(np.nanmedian(lst))
    }
    if len(percentages) > 0:
        percentages = [max(1e-7, min(p, 100 - 1e-7)) for p in percentages]
        percentiles = np.nanpercentile(lst, percentages)
        for ptage, ptile in zip(percentages, percentiles):
            ret["p_{}".format(ptage)] = float(ptile)

    if isinstance(prec, int):
        ret = {k: round(v, prec) for k, v in ret.items()}

    return ret


class OnlineStatEstim:
    """online estimation of min, max, mean, median, percentile"""

    def __init__(self, percentages=[]):
        """percentages: List[float] in (0, 100)"""
        for p in percentages:
            assert 0 < p < 100, "percentages should be within open interval (0, 100)"
        self.percentages = [max(1e-7, min(p, 100 - 1e-7)) for p in percentages]
        self.avg_std = MeanValue()
        self.reset()

    def __call__(self, x):
        """x: List[int|float]"""
        if isinstance(x, str):
            x = float(x)
        if isinstance(x, (int, float)):
            x = [x]

        x = np.asarray(x, dtype=float).flatten()

        # min, max
        self.min = min(self.min, float(x.min()))
        self.max = max(self.max, float(x.max()))
        # mean & standard deviation
        self.avg_std.add(x.sum(), x.size)
        # rank-based statistics: quantile/percentile
        self.digest.batch_update(x)

    def reset(self):
        self.min = math.inf
        self.max = - math.inf
        self.avg_std.reset() # mean & standard deviation
        from tdigest import TDigest # for online percentile estimation
        self.digest = TDigest() # rank-based statistics: quantile/percentile

    def value(self, prec=None):
        mean, std = self.avg_std.value(prec)
        median = self.digest.percentile(50)
        ans = {
            "min": round(self.min, prec) if isinstance(prec, int) else self.min,
            "max": round(self.max, prec) if isinstance(prec, int) else self.max,
            "mean": mean,
            "std": std,
            "median": round(median, prec) if isinstance(prec, int) else median
        }
        if len(self.percentages) > 0:
            ans["percentile"] = {}
            for p in self.percentages:
                v = self.digest.percentile(p)
                if isinstance(prec, int):
                    v = round(v, prec)

                ans["percentile"][str(p)] = v

        return ans


def np_smallest_dtype(arr, return_dtype=False):
    """decide the smallest suitable numpy integer dtype for an integer array
    Args:
        arr: numpy.ndarray of integer dtype
        return_dtype: bool = False, return the chosen dtype. If False, cast
            the input array to the chosen dtype and return it.
    Returns:
        if return_dtype:
            dtype: the smallest numpy ingeter dtype that suits the input array
        else:
            arr: the input array cast to the chosen dtype
    """
    assert np.issubdtype(arr.dtype, np.integer), 'Expect array with integer dtype, got {}'.format(arr.dtype)
    if 0 == arr.size:
        return np.uint8 if return_dtype else arr.astype(np.uint8)

    min_val = np.min(arr)
    max_val = np.max(arr)
    type_list = [np.uint8, np.uint16, np.uint32, np.uint64]
    if min_val < 0:
        type_list = [np.int8, np.int16, np.int32, np.int64]

    for d_type in type_list:
        if np.iinfo(d_type).min <= min_val and np.iinfo(d_type).max >= max_val:
            return d_type if return_dtype else arr.astype(d_type)

    raise ValueError('Could not find a dtype for the array.')


def np_compressed_size(array, order):
    """Size of a NumPy array when saved as a compressed NPZ file, in bytes.
    array: numpy.ndarray
    order: in {C, F}
    """
    order = order.upper()
    assert order in {"C", "F"}, f"`order` must be 'C' or 'F', got {order}"
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, data=np.asarray(array, order=order))
        return buffer.tell()


def np_best_compression_order(
    array: np.ndarray,
    *,
    min_nbytes: int = 1,
    min_saving_bytes: int = 1,
    min_saving_ratio: float = 0,
    return_order: bool = False,
):
    """Choose numpy.ndarray order (C or F) so it is smaller when compressed in npz.
    Args:
        array: numpy.ndarray
        min_nbytes: int = 1, if the array is smaller than this, don't change its order.
        min_saving_bytes: int = 1, if the new order saves fewer bytes than this, don't change it.
        min_saving_ratio: float = 0, if the new order saves fewer bytes than this fraction of the original size, don't change it.
        return_order: bool = False, if True, return the order ('C' or 'F'); if False, return the re-ordered array.
    """
    if array.dtype.hasobject:
        raise TypeError("Object arrays are not supported")

    current = (
        "F"
        if array.flags.f_contiguous and not array.flags.c_contiguous
        else "C"
    )

    def _result(order):
        return order if return_order else np.asarray(array, order=order)

    # Includes scalars, 1-D arrays, empty arrays, and shapes like (N, 1).
    if (
        sum(length > 1 for length in array.shape) < 2
        or array.nbytes < min_nbytes
    ):
        return _result(current)

    other = "F" if current == "C" else "C"
    current_size = np_compressed_size(array, current)
    other_size = np_compressed_size(array, other)
    saving = current_size - other_size

    if (
        saving > 0
        and saving >= min_saving_bytes
        and saving / current_size >= min_saving_ratio
    ):
        return _result(other)

    return _result(current)
