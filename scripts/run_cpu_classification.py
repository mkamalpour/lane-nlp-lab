#!/usr/bin/env python
"""
NLP Lab - CPU-Friendly Complete Classification Runner
Unified, customizable script for running classic ML experiments on all 7 datasets.

Usage:
    python run_cpu_classification.py [options]

Examples:
    # Quick test (2 datasets, 3 models, clean only)
    python run_cpu_classification.py --quick

    # Full CPU run (7 datasets, all models, 0% and 20% noise)
    python run_cpu_classification.py --full

    # Custom: specific datasets and models
    python run_cpu_classification.py --datasets sst5 goemotions yelp --models logistic_regression linear_svm random_forest --noise 0.0 0.2 --seeds 0 1

    # Noise type comparison
    python run_cpu_classification.py --noise-types paper_shuffle symmetric ordinal centroid --datasets sst5 goemotions
"""

import sys
import argparse
import time
import warnings
from pathlib import Path
from datetime import datetime
from collections import Counter
import numpy as np
import pandas as pd
import json

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))

from nlp_lab.data.datasets import load_dataset_splits
from nlp_lab.data.noise import make_noisy_labels
from nlp_lab.models.classic import ClassicTextClassifier, ALL_MODEL_CONFIGS
from nlp_lab.utils.paths import RESULTS_DIR
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed


# ============================================================
# CONFIGURATION - Modify these for custom runs
# ============================================================

DEFAULT_DATASETS = {
    'sst5': {'name': 'SST-5', 'task': 'Sentiment (5-class)', 'has_val': True, 'max_samples': None, 'n_classes': 5},
    'goemotions': {'name': 'GoEmotions', 'task': 'Emotion (28-class)', 'has_val': True, 'max_samples': None, 'n_classes': 28},
    'yelp': {'name': 'Yelp Review Full', 'task': 'Rating (5-class)', 'has_val': False, 'max_samples': 10000, 'n_classes': 5},
    'yahoo': {'name': 'Yahoo Answers', 'task': 'Topic (10-class)', 'has_val': False, 'max_samples': 10000, 'n_classes': 10},
    'dbpedia': {'name': 'DBpedia', 'task': 'Ontology (14-class)', 'has_val': False, 'max_samples': 10000, 'n_classes': 14},
    'imdb': {'name': 'IMDB', 'task': 'Sentiment (2-class)', 'has_val': False, 'max_samples': 10000, 'n_classes': 2},
    'agnews': {'name': 'AG News', 'task': 'Topic (4-class)', 'has_val': False, 'max_samples': 10000, 'n_classes': 4},
}

ALL_MODELS = [
    'naive_bayes',
    'logistic_regression',
    'logistic_regression_saga',
    'linear_svm',
    'sgd_svm',
    'knn',
    'decision_tree',
    'random_forest',
    'xgboost',
]

# Fast models for quick testing
FAST_MODELS = ['naive_bayes', 'logistic_regression', 'linear_svm', 'random_forest']

ALL_NOISE_TYPES = ['paper_shuffle', 'symmetric', 'asymmetric', 'ordinal', 'centroid', 'emotion_wheel']

# Output directory
OUTPUT_DIR = RESULTS_DIR / "classic"


# ============================================================
# CORE FUNCTIONS
# ============================================================

def ensure_splits(data, has_val, seed=42):
    """Ensure train/val/test splits exist."""
    if has_val and 'val' in data:
        return data
    train_df = data['train']
    X, y = train_df['text'].tolist(), train_df['label'].values
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=seed, stratify=y)
    new = data.copy()
    new['train'] = pd.DataFrame({'text': X_tr, 'label': y_tr})
    new['val'] = pd.DataFrame({'text': X_val, 'label': y_val})
    return new


def limit_dataset(data, max_samples, seed=42):
    """Limit dataset size for CPU feasibility."""
    if max_samples is None:
        return data
    new_data = {}
    for split, df in data.items():
        if len(df) > max_samples:
            new_data[split] = df.sample(n=max_samples, random_state=seed, replace=False)
        else:
            new_data[split] = df
    return new_data


def run_single_experiment(args):
    """Run one model-dataset-noise-seed combination."""
    ds_key, info, noise_type, rate, seed, model_key = args
    
    if model_key not in ALL_MODEL_CONFIGS:
        return None
    
    try:
        data = load_dataset_splits(ds_key)
        data = ensure_splits(data, info['has_val'])
        data = limit_dataset(data, info['max_samples'])
        
        train_texts = data['train']['text'].tolist()
        train_labels = data['train']['label'].values
        val_texts = data['val']['text'].tolist()
        val_labels = data['val']['label'].values
        test_texts = data['test']['text'].tolist()
        test_labels = data['test']['label'].values
        
        if rate == 0:
            noisy = train_labels.copy()
            realized = 0.0
        else:
            noisy, realized = make_noisy_labels(
                train_texts, train_labels, info['n_classes'],
                noise_type, rate, seed=seed
            )
        
        cfg = ALL_MODEL_CONFIGS[model_key]
        clf = ClassicTextClassifier(model_key)
        clf.fit(train_texts, noisy, val_texts, val_labels, tune=True)
        
        test_m = clf.evaluate(test_texts, test_labels)
        val_m = clf.evaluate(val_texts, val_labels)
        
        return {
            'dataset': info['name'],
            'dataset_key': ds_key,
            'model': cfg.name,
            'model_key': model_key,
            'noise_type': noise_type,
            'noise_rate': rate,
            'realized_rate': realized,
            'seed': seed,
            'val_macro_f1': val_m['macro_f1'],
            'test_macro_f1': test_m['macro_f1'],
            'test_accuracy': test_m['accuracy'],
            'test_weighted_f1': test_m['weighted_f1'],
        }
    except Exception as e:
        return {'error': str(e), 'dataset': info['name'], 'model': model_key, 'noise_type': noise_type, 'rate': rate, 'seed': seed}


def register_local(path):
    """Describe a user's own file so it can run like a built-in dataset."""
    splits = load_dataset_splits(path)
    DEFAULT_DATASETS[path] = {'name': Path(path).stem, 'task': 'Custom', 'has_val': True,
                              'max_samples': None, 'n_classes': int(splits['train']['label'].nunique())}


def build_tasks(datasets, models, noise_types, noise_rates, seeds):
    """Build all task combinations."""
    tasks = []
    for ds_key in datasets:
        info = DEFAULT_DATASETS[ds_key]
        info['n_classes'] = info['n_classes']
        for noise_type in noise_types:
            for rate in noise_rates:
                for seed in seeds:
                    for model_key in models:
                        tasks.append((ds_key, info, noise_type, rate, seed, model_key))
    return tasks


def run_experiments(tasks, n_jobs=-1, verbose=10):
    """Run all experiments in parallel."""
    print(f"Running {len(tasks)} experiments with {n_jobs} jobs...")
    start = time.time()
    
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(run_single_experiment)(task) for task in tasks
    )
    
    all_results = [r for r in results if r is not None and 'error' not in r]
    errors = [r for r in results if r is not None and 'error' in r]
    
    df = pd.DataFrame(all_results)
    
    if errors:
        print(f"\nErrors: {len(errors)}")
        for e in errors[:5]:
            print(f"  {e}")
    
    print(f"Completed {len(all_results)} experiments in {(time.time()-start)/60:.1f} min")
    return df


def generate_report(df, output_path):
    """Generate markdown report."""
    with open(output_path, 'w') as f:
        f.write("# NLP Lab - CPU Classification Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Total Experiments:** {len(df):,}\n\n")
        
        if len(df) == 0:
            f.write("No experiments completed.\n")
            return
        
        # Overall ranking
        clean = df[df['noise_rate'] == 0]
        if len(clean) > 0:
            f.write("## Overall Model Ranking (Clean - Macro-F1)\n\n")
            rank = clean.groupby('model')['test_macro_f1'].mean().sort_values(ascending=False)
            f.write("| Rank | Model | Macro-F1 | Accuracy |\n|------|-------|----------|----------|\n")
            for i, (m, s) in enumerate(rank.items(), 1):
                acc = clean[clean['model']==m]['test_accuracy'].mean()
                f.write(f"| {i} | {m} | {s:.4f} | {acc:.4f} |\n")
            f.write("\n")
        
        # Per-dataset
        f.write("## Per-Dataset Results\n\n")
        for dn in sorted(df['dataset'].unique()):
            dr = df[df['dataset'] == dn]
            f.write(f"### {dn}\n\n")
            
            cr = dr[dr['noise_rate'] == 0]
            if len(cr) > 0:
                f.write("**Clean (0%)**\n\n")
                f.write("| Model | Macro-F1 | Accuracy |\n|-------|----------|----------|\n")
                for m in sorted(dr['model'].unique()):
                    md = cr[cr['model'] == m]
                    if len(md) > 0:
                        f.write(f"| {m} | {md['test_macro_f1'].mean():.4f}±{md['test_macro_f1'].std():.4f} | "
                               f"{md['test_accuracy'].mean():.4f}±{md['test_accuracy'].std():.4f} |\n")
                f.write("\n")
            
            # Noise robustness
            f.write("**Noise Robustness (Macro-F1)**\n\n")
            rates = sorted(dr['noise_rate'].unique())
            f.write("| Model | " + " | ".join([f"{r:.0%}" for r in rates]) + " |\n")
            f.write("|-------|" + "|".join(["-----" for _ in rates]) + "|\n")
            for m in sorted(dr['model'].unique()):
                md = dr[dr['model'] == m]
                row = f"| {m} "
                for r in rates:
                    rd = md[md['noise_rate'] == r]
                    if len(rd) > 0:
                        row += f"| {rd['test_macro_f1'].mean():.3f}±{rd['test_macro_f1'].std():.3f} "
                    else:
                        row += "| N/A "
                f.write(row + "|\n")
            f.write("\n")
        
        f.write(f"\n---\n*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")


def save_config(args, output_path):
    """Save run configuration for reproducibility."""
    config = {
        'timestamp': datetime.now().isoformat(),
        'datasets': args.datasets,
        'models': args.models,
        'noise_types': args.noise_types,
        'noise_rates': args.noise_rates,
        'seeds': args.seeds,
        'n_jobs': args.jobs,
        'max_samples_per_dataset': {k: DEFAULT_DATASETS[k]['max_samples'] for k in args.datasets}
    }
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='NLP Lab CPU Classification Runner')
    
    # Dataset selection
    parser.add_argument('--datasets', nargs='+', 
                       default=['sst5', 'goemotions'],
                       help='Datasets to run')
    
    # Model selection
    parser.add_argument('--models', nargs='+',
                       choices=list(ALL_MODEL_CONFIGS.keys()),
                       default=['naive_bayes', 'logistic_regression', 'linear_svm'],
                       help='Models to run')
    parser.add_argument('--fast-models', action='store_true',
                       help='Use fast models only (NB, LR, SVM, RF)')
    
    # Noise configuration
    parser.add_argument('--noise-types', nargs='+',
                       choices=ALL_NOISE_TYPES,
                       default=['paper_shuffle'],
                       help='Noise types to test')
    parser.add_argument('--noise-rates', nargs='+', type=float,
                       default=[0.0, 0.2],
                       help='Noise rates (e.g., 0.0 0.2 0.4)')
    parser.add_argument('--seeds', nargs='+', type=int,
                       default=[0],
                       help='Random seeds')
    
    # Quick presets
    parser.add_argument('--quick', action='store_true',
                       help='Quick test: 2 datasets, 3 fast models, clean+20%% noise, 1 seed')
    parser.add_argument('--full', action='store_true',
                       help='Full run: 7 datasets, 10 models, 0/20%% noise, 1 seed')
    
    # Execution
    parser.add_argument('--jobs', type=int, default=-1,
                       help='Parallel jobs (-1 for all cores)')
    parser.add_argument('--no-parallel', action='store_true',
                       help='Run sequentially (for debugging)')
    
    # Output
    parser.add_argument('--output-dir', type=str, default=str(OUTPUT_DIR),
                       help='Output directory')
    parser.add_argument('--report-name', type=str, default='cpu_classification_report.md',
                       help='Report filename')
    
    args = parser.parse_args()
    
    # Apply presets
    if args.quick:
        args.datasets = ['sst5', 'goemotions']
        args.models = FAST_MODELS[:3]
        args.noise_rates = [0.0, 0.2]
        args.seeds = [0]
        args.noise_types = ['paper_shuffle']
        print("QUICK MODE: 2 datasets, 3 models, 2 noise rates, 1 seed")
    
    if args.full:
        args.datasets = list(DEFAULT_DATASETS.keys())
        args.models = [m for m in ALL_MODELS]
        args.noise_rates = [0.0, 0.2]
        args.seeds = [0]
        args.noise_types = ['paper_shuffle']
        print("FULL MODE: 7 datasets, 9 models, 2 noise rates, 1 seed")
    
    if args.fast_models:
        args.models = FAST_MODELS
    
    # Validate datasets
    for d in args.datasets:
        if Path(d).suffix.lower() in {'.csv', '.jsonl', '.parquet'}:
            register_local(d)
        if d not in DEFAULT_DATASETS:
            print(f"Error: Unknown dataset '{d}'")
            return 1
    
    # Validate models
    for m in args.models:
        if m not in ALL_MODEL_CONFIGS:
            print(f"Error: Unknown model '{m}'")
            return 1
    
    # Setup output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    config_path = output_dir / f"run_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_config(args, config_path)
    print(f"Config saved: {config_path}")
    
    # Print run summary
    print("="*70)
    print("NLP LAB CPU CLASSIFICATION")
    print("="*70)
    print(f"Datasets: {args.datasets}")
    print(f"Models: {args.models}")
    print(f"Noise types: {args.noise_types}")
    print(f"Noise rates: {args.noise_rates}")
    print(f"Seeds: {args.seeds}")
    print(f"Parallel jobs: {1 if args.no_parallel else args.jobs}")
    print("="*70)
    
    # Build tasks
    tasks = build_tasks(args.datasets, args.models, args.noise_types, args.noise_rates, args.seeds)
    print(f"Total tasks: {len(tasks)}")
    
    # Run
    start = time.time()
    if args.no_parallel:
        print("Running sequentially...")
        results = [run_single_experiment(t) for t in tasks]
    else:
        results = Parallel(n_jobs=args.jobs, verbose=10)(
            delayed(run_single_experiment)(t) for t in tasks
        )
    
    all_results = [r for r in results if r is not None and 'error' not in r]
    df = pd.DataFrame(all_results)
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = Path(args.output_dir) / f"results_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Results saved: {csv_path}")
    
    # Generate report
    report_path = Path(args.output_dir) / args.report_name
    generate_report(df, report_path)
    print(f"Report saved: {report_path}")
    
    print(f"\n{'='*70}")
    print(f"COMPLETE in {(time.time()-start)/60:.1f} min")
    print(f"Experiments: {len(df)}")
    print(f"Results: {csv_path}")
    print(f"Report: {report_path}")
    print(f"Config: {config_path}")
    print("="*70)
    return 0


if __name__ == "__main__":
    import pandas as pd
    sys.exit(main())
