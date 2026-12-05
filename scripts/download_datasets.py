#!/usr/bin/env python
"""
Download all LANE paper datasets and additional NLP datasets.
Run this script to populate the cache with all required datasets.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from lane_lab.data import (
    download_all_lane,
    download_dataset,
    list_datasets,
    LANE_DATASETS,
    ADDITIONAL_DATASETS,
)
from lane_lab.utils.cache import get_cache_manager
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    print("=" * 60)
    print("LANE Lab Dataset Downloader")
    print("=" * 60)
    
    # Initialize cache manager
    cache = get_cache_manager(
        cache_dir="H:/Lane_cache",
        max_size_gb=100,
        compression="zstd",
    )
    
    print(f"\nCache directory: {cache.cache_dir}")
    print(f"Max cache size: {cache.max_size_bytes / 1024**3:.1f} GB")
    
    # Show available datasets
    print("\n" + "=" * 60)
    print("AVAILABLE DATASETS")
    print("=" * 60)
    
    print("\n📋 LANE Paper Datasets (10):")
    for key, info in LANE_DATASETS.items():
        status = "✓ Cached" if cache.exists(f"dataset:{key}") else "○ Not cached"
        print(f"  {key:15s} - {info.name:25s} ({info.num_classes} classes) - {status}")
    
    print("\n📚 Additional NLP Datasets:")
    for key, info in ADDITIONAL_DATASETS.items():
        status = "✓ Cached" if cache.exists(f"dataset:{key}") else "○ Not cached"
        print(f"  {key:20s} - {info.name:25s} ({info.num_classes or 'N/A'} classes) - {status}")
    
    # Download LANE datasets
    print("\n" + "=" * 60)
    print("DOWNLOADING LANE PAPER DATASETS")
    print("=" * 60)
    
    results = download_all_lane(cache_dir="H:/Lane_cache/datasets", force=False)
    
    print(f"\n✅ Successfully downloaded {len(results)} datasets:")
    for key, path in results.items():
        size_mb = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1024**2
        print(f"  {key:15s} -> {path} ({size_mb:.1f} MB)")
        # Cache it
        cache.put(f"dataset:{key}", Path(path), tags=["dataset", "lane", key])
    
    # Show cache stats
    print("\n" + "=" * 60)
    print("CACHE STATISTICS")
    print("=" * 60)
    stats = cache.get_stats()
    print(f"Total entries: {stats['total_entries']}")
    print(f"Total size: {stats['total_size_gb']:.2f} GB / {stats['max_size_gb']:.1f} GB ({stats['usage_percent']:.1f}%)")
    print(f"Compressed entries: {stats['compressed_entries']}")
    
    print("\nBy tag:")
    for tag, info in stats['by_tag'].items():
        print(f"  {tag:20s}: {info['count']:3d} entries, {info['size_bytes']/1024**2:.1f} MB")
    
    print("\n" + "=" * 60)
    print("DONE! All LANE paper datasets are ready.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run the UI: python app.py")
    print("  2. Or run experiments: python -m lane_lab.scripts.run_experiment")
    print("  3. Check cache: H:/Lane_cache")


if __name__ == "__main__":
    main()