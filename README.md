# STRATA: Workload-Aware Multi-Tier Caching for Deep Learning Data Pipelines

This release provides the STRATA SSD cache library and its Python interface for training job on Linux. The cache uses the sampler order to look ahead and prefetch upcoming samples. It can reuse SSD space reclaimed from consumed preprocessing results to store prefetched raw data.

A **raw** entry contains the original file bytes, such as an encoded JPEG. A **partial** entry contains the serialized result of deterministic preprocessing, such as decoding and resizing. Training code applies random augmentation on each access after retrieving or computing the partial.

## Installation

Download the wheel from [Release v0.1.2](https://github.com/wcy-111/STRATA-Workload-Aware-Multi-Tier-Caching-for-Deep-Learning-Data-Pipelines/releases/tag/v0.1.2). The build targets **CPython 3.8 on Linux x86-64**. Install `redis-server` through your system package manager and ensure it is available on `PATH`.

```bash
redis-server --version
python3.8 -m pip install ./strata_ssd-0.1.2-cp38-cp38-linux_x86_64.whl
```

For training, use a writable cache directory on a local SSD. Source files can reside on a local filesystem or on mounted storage such as NFS.

## Quick start

This example uses a temporary file and a deterministic byte transform to verify that a partial computed in one epoch can be read in the next.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from strata_ssd import SsdCache

with TemporaryDirectory(prefix="strata-example-") as directory:
    root = Path(directory)
    source = root / "sample.bin"
    source.write_bytes(b"  example sample  ")

    with SsdCache(
        cache_dir=root / "ssd",
        ssd_capacity_bytes=1_000_000,
        sample_paths=[source],
        partial_version="strip-v1",
    ) as cache:
        cache.begin_epoch(0, [0], next_order=[0])

        partial = cache.read_partial(0)
        if partial is None:
            partial = cache.read_raw(0).strip()
            cache.admit_partial(0, partial)

        cache.report_progress(1)

        cache.begin_epoch(1, [0])
        assert cache.read_partial(0) == b"example sample"
        cache.report_progress(1)

        print("Cache reuse verified")
```

## Integration with a training loop

1. Create `SsdCache` in the training process. Supply source paths in dataset index order, an SSD budget in **bytes**, and a `partial_version` that identifies your deterministic transform and serialization format. Use a new cache and identifier when that format changes.
2. Call `begin_epoch(epoch, order, next_order=None)` before starting the DataLoader iterator. Pass the exact zero-based index order that training will consume. With `drop_last`, include only indices in batches that will be used. If you supply `next_order`, use that same order for the next epoch.
3. For each sample, call `read_partial(index)` first. On a miss, call `read_raw(index)`, run deterministic preprocessing, and offer the resulting bytes with `admit_partial(index, payload)`. Apply random augmentation after this step.
4. After each completed batch, call `report_progress(consumed_samples)` from the training process. Pass the cumulative sample count for the current epoch. For two completed batches of 256 samples, report `256` and then `512`.
5. Use `stats()` to inspect SSD occupancy, cache hits, reclaimed bytes, and lookahead prefetch bytes.

With PyTorch DataLoader, use `num_workers=0` or Linux worker processes created with `fork`. Stop the workers before closing the cache. The `with` block closes the cache and releases its per-run resources.
