"""
Smart cache manager with deduplication, compression, and prefetching.
"""
import os
import hashlib
import json
import shutil
import gzip
import lz4.frame
import zstandard as zstd
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime
import logging
import xxhash
import threading

from lane_lab.utils.paths import CACHE_ROOT

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Cache entry metadata."""
    key: str
    path: str
    size_bytes: int
    checksum: str
    created_at: str
    accessed_at: str
    access_count: int = 0
    tags: List[str] = field(default_factory=list)
    compressed: bool = False
    compression_type: str = "none"  # none, gzip, lz4, zstd


class CacheManager:
    """Smart cache manager with deduplication, compression, and prefetching."""
    
    def __init__(
        self,
        cache_dir: str | Path = CACHE_ROOT,
        max_size_gb: float = 100,
        compression: str = "zstd",  # none, gzip, lz4, zstd
        deduplicate: bool = True,
        prefetch_enabled: bool = True,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_size_bytes = int(max_size_gb * 1024 * 1024 * 1024)
        self.compression = compression
        self.deduplicate = deduplicate
        self.prefetch_enabled = prefetch_enabled
        
        # Subdirectories
        self.datasets_dir = self.cache_dir / "datasets"
        self.models_dir = self.cache_dir / "models"
        self.results_dir = self.cache_dir / "results"
        self.temp_dir = self.cache_dir / "temp"
        
        for d in [self.datasets_dir, self.models_dir, self.results_dir, self.temp_dir]:
            d.mkdir(parents=True, exist_ok=True)
            
        # Metadata
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        self.entries: Dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self._load_metadata()
        
        # Checksum cache for deduplication
        self.checksum_to_path: Dict[str, Path] = {}
        self._build_checksum_index()
        
    def _load_metadata(self):
        """Load cache metadata."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r") as f:
                    data = json.load(f)
                for key, entry_data in data.items():
                    self.entries[key] = CacheEntry(**entry_data)
            except Exception as e:
                logger.warning(f"Failed to load cache metadata: {e}")
                
    def _save_metadata(self):
        """Save cache metadata."""
        with self._lock:
            data = {k: asdict(v) for k, v in self.entries.items()}
            with open(self.metadata_file, "w") as f:
                json.dump(data, f, indent=2)
                
    def _build_checksum_index(self):
        """Build checksum to path index for deduplication."""
        self.checksum_to_path = {}
        for entry in self.entries.values():
            if entry.checksum:
                path = Path(entry.path)
                if path.exists():
                    self.checksum_to_path[entry.checksum] = path
                    
    def _compute_checksum(self, path: Path) -> str:
        """Compute xxhash checksum of file."""
        hasher = xxhash.xxh64()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
        
    def _compress_file(self, src: Path, dst: Path) -> Tuple[int, str]:
        """Compress file and return (size, checksum)."""
        if self.compression == "gzip":
            with open(src, "rb") as f_in:
                with gzip.open(dst, "wb", compresslevel=3) as f_out:
                    shutil.copyfileobj(f_in, f_out)
        elif self.compression == "lz4":
            with open(src, "rb") as f_in:
                with lz4.frame.open(dst, "wb", compression_level=3) as f_out:
                    shutil.copyfileobj(f_in, f_out)
        elif self.compression == "zstd":
            cctx = zstd.ZstdCompressor(level=3)
            with open(src, "rb") as f_in:
                with cctx.stream_writer(open(dst, "wb")) as f_out:
                    shutil.copyfileobj(f_in, f_out)
        else:
            shutil.copy2(src, dst)
            
        size = dst.stat().st_size
        checksum = self._compute_checksum(dst)
        return size, checksum
        
    def _decompress_file(self, src: Path, dst: Path):
        """Decompress file."""
        if self.compression == "gzip":
            with gzip.open(src, "rb") as f_in:
                with open(dst, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
        elif self.compression == "lz4":
            with lz4.frame.open(src, "rb") as f_in:
                with open(dst, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
        elif self.compression == "zstd":
            dctx = zstd.ZstdDecompressor()
            with open(src, "rb") as f_in:
                with dctx.stream_reader(f_in) as reader:
                    with open(dst, "wb") as f_out:
                        shutil.copyfileobj(reader, f_out)
        else:
            shutil.copy2(src, dst)
            
    def _enforce_size_limit(self):
        """Enforce cache size limit by removing least recently used entries."""
        total_size = sum(e.size_bytes for e in self.entries.values())
        if total_size <= self.max_size_bytes:
            return
            
        # Sort by access time (oldest first)
        sorted_entries = sorted(
            self.entries.items(), 
            key=lambda x: x[1].accessed_at
        )
        
        for key, entry in sorted_entries:
            if total_size <= self.max_size_bytes * 0.9:  # Keep 10% buffer
                break
            self.remove(key)
            total_size = sum(e.size_bytes for e in self.entries.values())
            
    def put(self, key: str, src_path: Path, tags: List[str] = None) -> CacheEntry:
        """Add file to cache."""
        src_path = Path(src_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Source file not found: {src_path}")
            
        # Compute checksum
        checksum = self._compute_checksum(src_path)
        
        # Check for deduplication
        if self.deduplicate and checksum in self.checksum_to_path:
            existing_path = self.checksum_to_path[checksum]
            logger.info(f"Deduplicated {key} -> {existing_path}")
            entry = CacheEntry(
                key=key,
                path=str(existing_path),
                size_bytes=existing_path.stat().st_size,
                checksum=checksum,
                created_at=datetime.now().isoformat(),
                accessed_at=datetime.now().isoformat(),
                tags=tags or [],
                compressed=False,
                compression_type="none",
            )
            self.entries[key] = entry
            self._save_metadata()
            return entry
            
        # Determine destination
        if self.compression != "none":
            dst_path = self.cache_dir / "objects" / f"{checksum}.{self.compression}"
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            size, stored_checksum = self._compress_file(src_path, dst_path)
            compressed = True
            compression_type = self.compression
        else:
            dst_path = self.cache_dir / "objects" / checksum
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            size = dst_path.stat().st_size
            stored_checksum = checksum
            compressed = False
            compression_type = "none"
            
        # Create entry
        entry = CacheEntry(
            key=key,
            path=str(dst_path),
            size_bytes=size,
            checksum=stored_checksum,
            created_at=datetime.now().isoformat(),
            accessed_at=datetime.now().isoformat(),
            tags=tags or [],
            compressed=compressed,
            compression_type=compression_type,
        )
        
        with self._lock:
            self.entries[key] = entry
            self.checksum_to_path[stored_checksum] = dst_path
            self._save_metadata()
            self._enforce_size_limit()
            
        logger.info(f"Cached {key} ({size/1024/1024:.2f} MB)")
        return entry
        
    def get(self, key: str, dst_path: Optional[Path] = None) -> Optional[Path]:
        """Retrieve file from cache."""
        if key not in self.entries:
            return None
            
        entry = self.entries[key]
        src_path = Path(entry.path)
        
        if not src_path.exists():
            logger.warning(f"Cache entry {key} file missing: {src_path}")
            self.remove(key)
            return None
            
        # Update access info
        entry.access_count += 1
        entry.accessed_at = datetime.now().isoformat()
        self._save_metadata()
        
        if dst_path is None:
            # Return cached path directly (read-only)
            return src_path
            
        # Decompress if needed
        if entry.compressed:
            self._decompress_file(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
            
        return dst_path
        
    def get_path(self, key: str) -> Optional[Path]:
        """Get direct path to cached file (may be compressed)."""
        if key not in self.entries:
            return None
        return Path(self.entries[key].path)
        
    def exists(self, key: str) -> bool:
        """Check if key exists in cache."""
        if key not in self.entries:
            return False
        return Path(self.entries[key].path).exists()
        
    def remove(self, key: str) -> bool:
        """Remove entry from cache."""
        if key not in self.entries:
            return False
            
        entry = self.entries[key]
        path = Path(entry.path)
        
        # Only delete file if no other entries reference it
        ref_count = sum(1 for e in self.entries.values() if e.checksum == entry.checksum)
        if ref_count == 1 and path.exists():
            path.unlink()
            if entry.checksum in self.checksum_to_path:
                del self.checksum_to_path[entry.checksum]
                
        del self.entries[key]
        self._save_metadata()
        return True
        
    def clear(self, tags: List[str] = None):
        """Clear cache entries, optionally filtered by tags."""
        keys_to_remove = []
        for key, entry in self.entries.items():
            if tags is None or any(t in entry.tags for t in tags):
                keys_to_remove.append(key)
                
        for key in keys_to_remove:
            self.remove(key)
            
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_size = sum(e.size_bytes for e in self.entries.values())
        total_entries = len(self.entries)
        compressed_entries = sum(1 for e in self.entries.values() if e.compressed)
        
        # By tag
        tag_stats = {}
        for entry in self.entries.values():
            for tag in entry.tags:
                if tag not in tag_stats:
                    tag_stats[tag] = {"count": 0, "size_bytes": 0}
                tag_stats[tag]["count"] += 1
                tag_stats[tag]["size_bytes"] += entry.size_bytes
                
        return {
            "total_entries": total_entries,
            "total_size_gb": total_size / 1024 / 1024 / 1024,
            "total_size_bytes": total_size,
            "compressed_entries": compressed_entries,
            "max_size_gb": self.max_size_bytes / 1024 / 1024 / 1024,
            "usage_percent": (total_size / self.max_size_bytes) * 100,
            "by_tag": tag_stats,
        }
        
    def list_entries(self, tag: str = None) -> List[CacheEntry]:
        """List cache entries."""
        entries = list(self.entries.values())
        if tag:
            entries = [e for e in entries if tag in e.tags]
        return sorted(entries, key=lambda e: e.accessed_at, reverse=True)
        
    def prefetch(self, keys: List[str]):
        """Prefetch entries (verify they exist and are accessible)."""
        if not self.prefetch_enabled:
            return
        for key in keys:
            if key in self.entries:
                path = Path(self.entries[key].path)
                if not path.exists():
                    logger.warning(f"Prefetch failed: {key} missing at {path}")
                    
    def cleanup_orphaned(self):
        """Remove orphaned files in objects directory."""
        objects_dir = self.cache_dir / "objects"
        if not objects_dir.exists():
            return
            
        referenced_checksums = set(e.checksum for e in self.entries.values())
        removed = 0
        
        for file_path in objects_dir.iterdir():
            if file_path.is_file():
                # Extract checksum from filename
                checksum = file_path.stem
                if checksum not in referenced_checksums:
                    file_path.unlink()
                    removed += 1
                    
        logger.info(f"Cleaned up {removed} orphaned files")
        return removed


# Global cache manager instance
_global_cache: Optional[CacheManager] = None


def get_cache_manager(**kwargs) -> CacheManager:
    """Get or create global cache manager."""
    global _global_cache
    if _global_cache is None:
        _global_cache = CacheManager(**kwargs)
    return _global_cache


def cache_dataset(name: str, path: Path, **kwargs) -> CacheEntry:
    """Cache a dataset."""
    cache = get_cache_manager()
    return cache.put(f"dataset:{name}", path, tags=["dataset", name], **kwargs)


def get_cached_dataset(name: str) -> Optional[Path]:
    """Get cached dataset path."""
    cache = get_cache_manager()
    return cache.get_path(f"dataset:{name}")


def cache_model(name: str, path: Path, **kwargs) -> CacheEntry:
    """Cache a model."""
    cache = get_cache_manager()
    return cache.put(f"model:{name}", path, tags=["model", name], **kwargs)


def get_cached_model(name: str) -> Optional[Path]:
    """Get cached model path."""
    cache = get_cache_manager()
    return cache.get_path(f"model:{name}")


def cache_result(name: str, path: Path, **kwargs) -> CacheEntry:
    """Cache a result."""
    cache = get_cache_manager()
    return cache.put(f"result:{name}", path, tags=["result", name], **kwargs)
