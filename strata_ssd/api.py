"""
Setup
-----
Install the wheel for your CPython version and Linux architecture. For the
CPython 3.8 x86-64 build, run this in the directory containing the wheel.

    python3.8 -m pip install ./strata_ssd-0.1.2-cp38-cp38-linux_x86_64.whl

Install redis-server through your system package manager and make sure
redis-server --version works in the training shell. The library starts a
dedicated Redis process for the run. Provide a writable cache directory on a
local SSD and readable sample paths, which can include files on mounted NFS.

Example
-------
This example uses a temporary file and a simple deterministic byte transform.
Use your Dataset's own decoder and deterministic preprocessing for images,
and apply random augmentation after retrieving the partial.

>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> from strata_ssd import SsdCache
>>> with TemporaryDirectory(prefix="strata-example-") as directory:
...     root = Path(directory)
...     source = root / "sample.bin"
...     _ = source.write_bytes(b"  example sample  ")
...     with SsdCache(root / "ssd", 1_000_000, [source], "strip-v1") as cache:
...         cache.begin_epoch(0, [0], next_order=[0])
...         partial = cache.read_partial(0)
...         if partial is None:
...             partial = cache.read_raw(0).strip()
...             _ = cache.admit_partial(0, partial)
...         cache.report_progress(1)
...         cache.begin_epoch(1, [0])
...         assert cache.read_partial(0) == b"example sample"
...         cache.report_progress(1)
...         print("Cache reuse verified")
Cache reuse verified
"""

from ._core import CacheCore as _CacheCore


class SsdCache:
    """Cache original bytes and deterministic preprocessing results for training job.

    A partial is the serialized result of deterministic preprocessing,
    such as decoding and resizing an image. The library manages cache
    placement internally. SSD prefetch can reuse space released by
    consumed partials.

    Create the cache in the training process. With PyTorch DataLoader, use
    num_workers=0 or Linux worker processes created with fork. The training
    process publishes sampler plans and reports completed batches. Workers
    read samples and admit partials through the inherited cache. Stop the
    workers before closing the cache in the training process.
    """

    __slots__ = ("_core",)

    def __init__(self, cache_dir, ssd_capacity_bytes, sample_paths, partial_version):
        """Create the cache for a single run.

        Parameters
        ----------
        cache_dir : str or os.PathLike
            Writable parent directory on the local SSD. The cache creates
            and owns a separate subdirectory under this path.
        ssd_capacity_bytes : int
            Positive budget for cached SSD payloads in bytes. For example,
            provide 90_000_000_000 for 90 GB. Leave free space for metadata
            and temporary writes.
        sample_paths : iterable of str or os.PathLike
            Nonempty collection of source paths in dataset index order.
            Each index used by the sampler refers to a position in this
            collection. Use absolute paths when starting DataLoader workers.
        partial_version : str
            A nonempty identifier you choose for your deterministic transform
            and serialization format, for example "rgb-resize224-v1". Use a
            new cache and identifier when changing the partial representation.
        """
        self._core = _CacheCore(cache_dir, ssd_capacity_bytes, sample_paths, partial_version)

    def __enter__(self):
        """Return this cache for use in a with block."""
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Close the cache at the end of a with block.

        Parameters
        ----------
        exc_type : type or None
            Exception class supplied by Python, or None on normal exit.
        exc : BaseException or None
            Exception instance supplied by Python, or None on normal exit.
        traceback : types.TracebackType or None
            Traceback supplied by Python, or None on normal exit.

        Any exception in the with block propagates to the caller.
        """
        self.close()

    def begin_epoch(self, epoch, order, next_order=None):
        """Publish the sampling plan in the training process before iteration.

        Parameters
        ----------
        epoch : int
            Nonnegative epoch number, typically starting at 0. Increase by one
            on each subsequent call. Finish reporting the previous epoch first.
        order : iterable of int
            Nonempty sequence in the exact order that the training loop will
            consume. Each value is a zero-based index into sample_paths.
            When using drop_last, pass only the indices in batches that will
            be used. Repeated indices are supported.
        next_order : iterable of int or None, optional
            Choose None when the next order is unavailable or this is the last
            epoch. Otherwise provide the next epoch's actual order with the
            same index rules. The library uses the plan to admit SSD partials
            for future use. Pass that same order at the next begin_epoch call.
        """
        self._core.begin_epoch(epoch, order, next_order)

    def read_partial(self, index):
        """Look up cached deterministic preprocessing bytes.

        Parameters
        ----------
        index : int
            Zero-based position of the requested sample in sample_paths.
            Call begin_epoch before reading samples.

        Returns
        -------
        bytes or None
            The serialized partial on a hit, or None on a miss.
        """
        return self._core.read_partial(index)

    def read_raw(self, index):
        """Read the original sample bytes from SSD, then from its source path.

        Parameters
        ----------
        index : int
            Zero-based position of the requested sample in sample_paths.
            Call begin_epoch before reading samples.

        Returns
        -------
        bytes
            Encoded source bytes, such as the contents of a JPEG file.
            The caller decodes and preprocesses these bytes.
        """
        return self._core.read_raw(index)

    def admit_partial(self, index, payload):
        """Offer deterministic preprocessing bytes to the cache.

        Parameters
        ----------
        index : int
            Zero-based position in sample_paths of the sample that produced
            this partial.
            Call begin_epoch before admitting samples.
        payload : bytes
            Nonempty serialized output of the deterministic transform named by
            partial_version. Keep the same byte format for reads and writes.
            Apply random transformations separately on each access.

        Returns
        -------
        bool
            True if this call wrote the partial to at least one cache tier.
            False if both tiers skipped the write, for example due to a
            duplicate key, lack of capacity, or lack of an SSD admission plan.
        """
        return self._core.admit_partial(index, payload)

    def report_progress(self, consumed_samples):
        """Report completed training progress from the training process.

        Parameters
        ----------
        consumed_samples : int
            Cumulative number of samples consumed in the current epoch, from
            0 through the length of order. Report a nondecreasing count after
            the training loop uses each batch. For two completed batches of
            size 256, report 256 and then 512. Report the full count before
            starting the next epoch.

        The reported positions drive SSD partial reclamation and raw prefetch.
        """
        self._core.report_progress(consumed_samples)

    def stats(self):
        """Return a dict mapping metric names to integer values.

        ssd_capacity_bytes is the SSD budget. ssd_used_bytes, ssd_raw_bytes
        and ssd_partial_bytes report total and per-representation occupancy.

        Event counters include ssd_partial_hits, ssd_hits for raw data,
        partial_evicted_bytes and lookahead_prefetch_bytes.
        Use stats().get with a default of zero for an event that has yet to
        be recorded. Worker counters appear after they flush their updates.
        """
        return self._core.stats()

    def close(self):
        """Release the cache resources owned by the calling process.

        After the workers stop, the training process closes its Redis process
        and removes the SSD subdirectory created for this run. A worker's
        close releases its own connections and flushes its counters. Repeated
        calls after a successful close are safe.
        """
        self._core.close()
