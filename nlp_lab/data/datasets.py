"""
Dataset downloaders and loaders for NLP Lab.
Supports all LANE paper datasets + additional NLP datasets.
"""
import os
import hashlib
import zipfile
import tarfile
import gzip
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from urllib.request import urlretrieve
from urllib.parse import urlparse
import pandas as pd
import numpy as np

from nlp_lab.utils.paths import DATASETS_DIR, configure_cache

configure_cache()

from datasets import load_dataset, DatasetDict, Dataset
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm
import logging
from .local import load_local_splits

logger = logging.getLogger(__name__)


@dataclass
class DatasetInfo:
    """Information about a dataset."""
    name: str
    hf_id: Optional[str] = None
    url: Optional[str] = None
    local_path: Optional[str] = None
    splits: Dict[str, str] = field(default_factory=dict)
    text_column: str = "text"
    label_column: str = "label"
    num_classes: Optional[int] = None
    class_names: Optional[List[str]] = None
    description: str = ""
    license: str = ""
    citation: str = ""


# LANE Paper Datasets (10 datasets from the paper)
LANE_DATASETS = {
    "sst5": DatasetInfo(
        name="SST-5",
        hf_id="SetFit/sst5",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="text",
        label_column="label",
        num_classes=5,
        class_names=["very negative", "negative", "neutral", "positive", "very positive"],
        description="Stanford Sentiment Treebank with 5 classes",
        license="MIT",
    ),
    "goemotions": DatasetInfo(
        name="GoEmotions",
        hf_id="google-research-datasets/go_emotions",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="text",
        label_column="labels",
        num_classes=28,
        class_names=["admiration", "amusement", "anger", "annoyance", "approval", "caring",
                     "confusion", "curiosity", "desire", "disappointment", "disapproval",
                     "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
                     "joy", "love", "nervousness", "optimism", "pride", "realization",
                     "relief", "remorse", "sadness", "surprise", "neutral"],
        description="GoEmotions dataset with 27 emotions + neutral (single-label subset)",
        license="MIT",
    ),
    "yelp": DatasetInfo(
        name="Yelp Review Full",
        hf_id="yelp_review_full",
        splits={"train": "train", "test": "test"},
        text_column="text",
        label_column="label",
        num_classes=5,
        class_names=["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
        description="Yelp review star ratings",
        license="custom",
    ),
    "yahoo": DatasetInfo(
        name="Yahoo Answers",
        hf_id="yahoo_answers_topics",
        splits={"train": "train", "test": "test"},
        text_column="question_content",
        label_column="topic",
        num_classes=10,
        class_names=["Society & Culture", "Science & Mathematics", "Health", "Education & Reference",
                     "Computers & Internet", "Sports", "Business & Finance", "Entertainment & Music",
                     "Family & Relationships", "Politics & Government"],
        description="Yahoo Answers topic classification",
        license="custom",
    ),
    "agnews": DatasetInfo(
        name="AG News",
        hf_id="ag_news",
        splits={"train": "train", "test": "test"},
        text_column="text",
        label_column="label",
        num_classes=4,
        class_names=["World", "Sports", "Business", "Sci/Tech"],
        description="AG News topic classification",
        license="custom",
    ),
    "dbpedia": DatasetInfo(
        name="DBpedia",
        hf_id="dbpedia_14",
        splits={"train": "train", "test": "test"},
        text_column="content",
        label_column="label",
        num_classes=14,
        class_names=["Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
                     "MeanOfTransportation", "Building", "NaturalPlace", "Village", "Animal",
                     "Plant", "Album", "Film", "WrittenWork"],
        description="DBpedia ontology classification",
        license="custom",
    ),
    "amazon": DatasetInfo(
        name="Amazon Review Full",
        hf_id="amazon_reviews_multi",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="review_body",
        label_column="stars",
        num_classes=5,
        class_names=["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
        description="Amazon product reviews in multiple languages",
        license="custom",
    ),
    "imdb": DatasetInfo(
        name="IMDB",
        hf_id="imdb",
        splits={"train": "train", "test": "test"},
        text_column="text",
        label_column="label",
        num_classes=2,
        class_names=["negative", "positive"],
        description="IMDB movie review sentiment",
        license="custom",
    ),
    "trec": DatasetInfo(
        name="TREC",
        hf_id="trec",
        splits={"train": "train", "test": "test"},
        text_column="text",
        label_column="coarse_label",
        num_classes=6,
        class_names=["DESC", "ENTY", "ABBR", "HUM", "NUM", "LOC"],
        description="TREC question classification",
        license="custom",
    ),
    "mnli": DatasetInfo(
        name="MNLI",
        hf_id="multi_nli",
        splits={"train": "train", "validation_matched": "validation_matched", "validation_mismatched": "validation_mismatched"},
        text_column="premise",
        label_column="label",
        num_classes=3,
        class_names=["entailment", "neutral", "contradiction"],
        description="Multi-Genre Natural Language Inference",
        license="custom",
    ),
}

# Additional NLP datasets for broader experimentation
ADDITIONAL_DATASETS = {
    "sst2": DatasetInfo(
        name="SST-2",
        hf_id="stanfordnlp/sst2",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence",
        label_column="label",
        num_classes=2,
        class_names=["negative", "positive"],
    ),
    "cola": DatasetInfo(
        name="CoLA",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence",
        label_column="label",
        num_classes=2,
        class_names=["unacceptable", "acceptable"],
    ),
    "mrpc": DatasetInfo(
        name="MRPC",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence1",
        label_column="label",
        num_classes=2,
        class_names=["not_equivalent", "equivalent"],
    ),
    "qqp": DatasetInfo(
        name="QQP",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question1",
        label_column="label",
        num_classes=2,
        class_names=["not_duplicate", "duplicate"],
    ),
    "qnli": DatasetInfo(
        name="QNLI",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question",
        label_column="label",
        num_classes=2,
        class_names=["not_entailment", "entailment"],
    ),
    "rte": DatasetInfo(
        name="RTE",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence1",
        label_column="label",
        num_classes=2,
        class_names=["not_entailment", "entailment"],
    ),
    "wnli": DatasetInfo(
        name="WNLI",
        hf_id="nyu-mll/glue",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence1",
        label_column="label",
        num_classes=2,
        class_names=["not_entailment", "entailment"],
    ),
    "snli": DatasetInfo(
        name="SNLI",
        hf_id="snli",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="premise",
        label_column="label",
        num_classes=3,
        class_names=["entailment", "neutral", "contradiction"],
    ),
    "squad": DatasetInfo(
        name="SQuAD",
        hf_id="squad",
        splits={"train": "train", "validation": "validation"},
        text_column="context",
        label_column="answers",
        num_classes=None,
        class_names=None,
    ),
    "boolq": DatasetInfo(
        name="BoolQ",
        hf_id="boolq",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question",
        label_column="answer",
        num_classes=2,
        class_names=["false", "true"],
    ),
    "piqa": DatasetInfo(
        name="PIQA",
        hf_id="piqa",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="goal",
        label_column="label",
        num_classes=2,
        class_names=["solution1", "solution2"],
    ),
    "hellaswag": DatasetInfo(
        name="HellaSwag",
        hf_id="hellaswag",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="ctx_a",
        label_column="label",
        num_classes=4,
        class_names=["ending_0", "ending_1", "ending_2", "ending_3"],
    ),
    "winogrande": DatasetInfo(
        name="Winogrande",
        hf_id="winogrande",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="sentence",
        label_column="answer",
        num_classes=2,
        class_names=["option1", "option2"],
    ),
    "arc_easy": DatasetInfo(
        name="ARC Easy",
        hf_id="ai2_arc",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question",
        label_column="answerKey",
        num_classes=4,
        class_names=["A", "B", "C", "D"],
    ),
    "arc_challenge": DatasetInfo(
        name="ARC Challenge",
        hf_id="ai2_arc",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question",
        label_column="answerKey",
        num_classes=4,
        class_names=["A", "B", "C", "D"],
    ),
    "obqa": DatasetInfo(
        name="OpenBookQA",
        hf_id="openbookqa",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question_stem",
        label_column="answerKey",
        num_classes=4,
        class_names=["A", "B", "C", "D"],
    ),
    "commonsense_qa": DatasetInfo(
        name="CommonsenseQA",
        hf_id="commonsense_qa",
        splits={"train": "train", "validation": "validation", "test": "test"},
        text_column="question",
        label_column="answerKey",
        num_classes=5,
        class_names=["A", "B", "C", "D", "E"],
    ),
}

ALL_DATASETS = {**LANE_DATASETS, **ADDITIONAL_DATASETS}


def _single_label(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return value[0] if len(value) == 1 else None
    return value


_PREPARED_DIRS = {
    "sst5": "sst_5",
    "yelp": "yelp_review_full",
    "yahoo": "yahoo_answers",
    "agnews": "ag_news",
}


class DatasetDownloader:
    """Downloads and manages datasets from multiple sources."""
    
    def __init__(self, cache_dir: Union[str, Path] = DATASETS_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.downloaded: Dict[str, Path] = {}
        
    def download_from_hf(self, dataset_info: DatasetInfo, force: bool = False) -> Path:
        """Download dataset from Hugging Face Hub."""
        # Use a consistent directory name based on the dataset key
        key = [k for k, v in {**LANE_DATASETS, **ADDITIONAL_DATASETS}.items() if v == dataset_info]
        if key:
            name = key[0].lower()
            dataset_dir = self.cache_dir / _PREPARED_DIRS.get(name, name)
            legacy_dir = self.cache_dir / name
            if not dataset_dir.exists() and (legacy_dir / ".downloaded").is_file() and not force:
                return legacy_dir
        else:
            dataset_dir = self.cache_dir / dataset_info.name.lower().replace(" ", "_").replace("-", "_")
        
        # Check if already downloaded
        marker_file = dataset_dir / ".downloaded"
        if marker_file.exists() and not force:
            logger.info(f"Dataset {dataset_info.name} already downloaded at {dataset_dir}")
            return dataset_dir
            
        logger.info(f"Downloading {dataset_info.name} from HF Hub...")
        
        try:
            if dataset_info.hf_id:
                # Use datasets library to download
                ds = load_dataset(dataset_info.hf_id, cache_dir=str(self.cache_dir / "hf_cache"))
                
                # Save to our cache structure
                dataset_dir.mkdir(parents=True, exist_ok=True)
                for split_name, split_key in dataset_info.splits.items():
                    if split_key in ds:
                        split_data = ds[split_key]
                        # Convert to pandas and save as parquet
                        df = split_data.to_pandas()
                        output_path = dataset_dir / f"{split_name}.parquet"
                        df.to_parquet(output_path, index=False)
                        logger.info(f"Saved {split_name} split: {len(df)} examples")
                
                marker_file.write_text(dataset_info.hf_id)
                self.downloaded[dataset_info.name] = dataset_dir
                return dataset_dir
        except Exception as e:
            logger.error(f"Failed to download {dataset_info.name}: {e}")
            raise
            
    def download_from_url(self, dataset_info: DatasetInfo, force: bool = False) -> Path:
        """Download dataset from a direct URL."""
        dataset_dir = self.cache_dir / dataset_info.name.lower().replace(" ", "_").replace("-", "_")
        marker_file = dataset_dir / ".downloaded"
        
        if marker_file.exists() and not force:
            return dataset_dir
            
        if not dataset_info.url:
            raise ValueError(f"No URL provided for {dataset_info.name}")
            
        logger.info(f"Downloading {dataset_info.name} from {dataset_info.url}...")
        
        # Download with progress bar
        zip_path = self.cache_dir / f"{dataset_info.name}.zip"
        
        def download_progress(block_num, block_size, total_size):
            if total_size > 0:
                percent = min(100, (block_num * block_size * 100) // total_size)
                print(f"\rDownloading: {percent}%", end="", flush=True)
                
        urlretrieve(dataset_info.url, zip_path, reporthook=download_progress)
        print()
        
        # Extract
        dataset_dir.mkdir(parents=True, exist_ok=True)
        if zip_path.suffix == ".zip":
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(dataset_dir)
        elif zip_path.suffix in [".tar", ".gz", ".tgz"]:
            with tarfile.open(zip_path, 'r:*') as tf:
                tf.extractall(dataset_dir)
                
        marker_file.write_text(dataset_info.url)
        zip_path.unlink()  # Clean up
        return dataset_dir
        
    def download_all_lane_datasets(self, force: bool = False) -> Dict[str, Path]:
        """Download all LANE paper datasets."""
        results = {}
        for key, info in LANE_DATASETS.items():
            try:
                path = self.download_from_hf(info, force)
                results[key] = path
            except Exception as e:
                logger.error(f"Failed to download {key}: {e}")
        return results
        
    def download_dataset(self, name: str, force: bool = False) -> Path:
        """Download a specific dataset by name."""
        name = name.lower()
        if name in LANE_DATASETS:
            return self.download_from_hf(LANE_DATASETS[name], force)
        elif name in ADDITIONAL_DATASETS:
            return self.download_from_hf(ADDITIONAL_DATASETS[name], force)
        else:
            raise ValueError(f"Unknown dataset: {name}. Available: {list(ALL_DATASETS.keys())}")
            
    def list_available(self) -> Dict[str, DatasetInfo]:
        """List all available datasets."""
        return ALL_DATASETS
        
    def list_downloaded(self) -> List[str]:
        """List already downloaded datasets."""
        return [d.name for d in self.cache_dir.iterdir() if d.is_dir() and (d / ".downloaded").exists()]


class DatasetLoader:
    """Loads datasets into a unified format for training."""
    
    def __init__(self, cache_dir: Union[str, Path] = DATASETS_DIR,
                 max_length: int = 512,
                 text_column: str = "text",
                 label_column: str = "label"):
        self.cache_dir = Path(cache_dir)
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column
        
    def load_split(self, dataset_name: str, split: str) -> pd.DataFrame:
        """Load a specific split of a dataset."""
        key = dataset_name.lower()
        dir_name = _PREPARED_DIRS.get(key, key)
        dataset_dir = self.cache_dir / dir_name
        if not dataset_dir.exists() and dir_name != key:
            dataset_dir = self.cache_dir / key
        split_file = dataset_dir / f"{split}.parquet"
        
        if not split_file.exists():
            # Try common alternatives
            for alt in [f"{split}.csv", f"{split}.jsonl", f"{split}.json"]:
                alt_file = dataset_dir / alt
                if alt_file.exists():
                    split_file = alt_file
                    break
                    
        if not split_file.exists():
            raise FileNotFoundError(f"Split {split} not found for dataset {dataset_name}")
            
        if split_file.suffix == ".parquet":
            return pd.read_parquet(split_file)
        elif split_file.suffix == ".csv":
            return pd.read_csv(split_file)
        elif split_file.suffix == ".jsonl":
            return pd.read_json(split_file, lines=True)
        elif split_file.suffix == ".json":
            return pd.read_json(split_file)
        else:
            raise ValueError(f"Unsupported file format: {split_file.suffix}")
            
    def load_dataset(self, dataset_name: str, 
                     train_split: str = "train",
                     val_split: str = "validation",
                     test_split: str = "test") -> Dict[str, pd.DataFrame]:
        """Load all splits of a dataset."""
        info = ALL_DATASETS.get(dataset_name.lower())
        if not info:
            raise ValueError(f"Unknown dataset: {dataset_name}")
            
        text_col = info.text_column or self.text_column
        label_col = info.label_column or self.label_column
        
        result = {}
        for split_key, split_name in info.splits.items():
            try:
                df = self.load_split(dataset_name, split_key)
                if dataset_name.lower() == "yahoo" and {"question_title", "question_content"} <= set(df):
                    df[text_col] = (
                        df["question_title"].fillna("").str.strip() + " "
                        + df["question_content"].fillna("").str.strip()
                    ).str.strip()
                # Standardize columns
                if text_col in df.columns and label_col in df.columns:
                    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
                    
                    if df["label"].map(lambda value: isinstance(value, (list, tuple, np.ndarray))).any():
                        df["label"] = df["label"].map(_single_label)
                        df = df.dropna(subset=["label"])
                        
                result[split_name] = df
            except FileNotFoundError:
                logger.warning(f"Split {split_key} not found for {dataset_name}")
                
        return result
        
    def prepare_for_training(self, df: pd.DataFrame, 
                             tokenizer=None,
                             max_length: Optional[int] = None) -> Dict[str, Any]:
        """Prepare dataframe for training (tokenize if tokenizer provided)."""
        max_len = max_length or self.max_length
        
        # Clean text
        df = df.copy()
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        
        # Ensure labels are numeric
        if df["label"].dtype == object:
            unique_labels = sorted(df["label"].unique())
            label_map = {l: i for i, l in enumerate(unique_labels)}
            df["label"] = df["label"].map(label_map)
            
        result = {
            "texts": df["text"].tolist(),
            "labels": df["label"].astype(int).tolist(),
            "num_classes": df["label"].nunique(),
            "class_names": [str(l) for l in sorted(df["label"].unique())]
        }
        
        if tokenizer:
            encodings = tokenizer(
                result["texts"],
                truncation=True,
                max_length=max_len,
                padding="max_length",
                return_tensors="pt"
            )
            result["input_ids"] = encodings["input_ids"]
            result["attention_mask"] = encodings["attention_mask"]
            
        return result


def get_dataset_info(name: str) -> Optional[DatasetInfo]:
    """Get dataset info by name."""
    return ALL_DATASETS.get(name.lower())


def list_datasets(category: Optional[str] = None) -> Dict[str, DatasetInfo]:
    """List datasets, optionally filtered by category."""
    if category == "lane":
        return LANE_DATASETS
    elif category == "additional":
        return ADDITIONAL_DATASETS
    return ALL_DATASETS


# Convenience functions
def download_dataset(name: str, cache_dir: Union[str, Path] = DATASETS_DIR, force: bool = False) -> Path:
    """Download a single dataset."""
    downloader = DatasetDownloader(cache_dir)
    return downloader.download_dataset(name, force)


def load_dataset_splits(name: str, cache_dir: Union[str, Path] = DATASETS_DIR,
                        max_length: int = 512) -> Dict[str, pd.DataFrame]:
    """Load all splits of a built-in dataset, or of your own file.

    A path ending in .csv, .jsonl or .parquet needs `text` and `label` columns.
    It is split per class into train/validation/test (seed 42) and its labels
    become integers 0..n-1 in sorted order.
    """
    if Path(name).suffix.lower() in {".csv", ".jsonl", ".parquet"}:
        splits, _ = load_local_splits(name, "text", "label", seed=42)
        names = sorted(splits["train"]["label"].unique())
        codes = {label: index for index, label in enumerate(names)}
        for frame in splits.values():
            frame["label"] = frame["label"].map(codes).astype(int)
        return splits
    loader = DatasetLoader(cache_dir, max_length)
    return loader.load_dataset(name)


def download_all_lane(cache_dir: Union[str, Path] = DATASETS_DIR, force: bool = False) -> Dict[str, Path]:
    """Download all LANE paper datasets."""
    downloader = DatasetDownloader(cache_dir)
    return downloader.download_all_lane_datasets(force)
