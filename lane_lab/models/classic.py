"""
Classic ML models for text classification.
All optimized for GPU where possible (XGBoost, LightGBM, CatBoost).
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score
import logging

logger = logging.getLogger(__name__)


@dataclass
class ClassicModelConfig:
    """Configuration for classic ML models."""
    name: str
    vectorizer_params: Dict[str, Any] = None
    model_params: Dict[str, Any] = None
    param_grid: Dict[str, List] = None
    use_gpu: bool = False


# Default configurations for each model
CLASSIC_MODEL_CONFIGS = {
    "naive_bayes": ClassicModelConfig(
        name="Naive Bayes",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 50000,
            "sublinear_tf": True,
        },
        model_params={"alpha": 1.0},
        param_grid={"alpha": [0.1, 0.5, 1.0, 2.0]},
    ),
    "logistic_regression": ClassicModelConfig(
        name="Logistic Regression",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 50000,
            "sublinear_tf": True,
        },
        model_params={"C": 1.0, "max_iter": 1000, "solver": "lbfgs", "n_jobs": -1},
        param_grid={"C": [0.1, 0.5, 1.0, 2.0, 5.0]},
    ),
    "logistic_regression_saga": ClassicModelConfig(
        name="Logistic Regression (SAGA)",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 100000,
            "sublinear_tf": True,
        },
        model_params={"C": 1.0, "max_iter": 1000, "solver": "saga", "n_jobs": -1},
        param_grid={"C": [0.1, 0.5, 1.0, 2.0, 5.0]},
    ),
    "linear_svm": ClassicModelConfig(
        name="Linear SVM",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 50000,
            "sublinear_tf": True,
        },
        model_params={"C": 1.0, "max_iter": 2000, "dual": "auto"},
        param_grid={"C": [0.1, 0.5, 1.0, 2.0]},
    ),
    "sgd_svm": ClassicModelConfig(
        name="SGD SVM",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 100000,
            "sublinear_tf": True,
        },
        model_params={"loss": "hinge", "penalty": "l2", "alpha": 1e-4, "max_iter": 1000, "n_jobs": -1},
        param_grid={"alpha": [1e-5, 1e-4, 1e-3, 1e-2]},
    ),
    "knn": ClassicModelConfig(
        name="KNN",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 30000,
            "sublinear_tf": True,
        },
        model_params={"n_neighbors": 5, "metric": "cosine", "algorithm": "brute", "n_jobs": -1},
        param_grid={"n_neighbors": [3, 5, 10, 15, 31]},
    ),
    "decision_tree": ClassicModelConfig(
        name="Decision Tree",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 20000,
            "sublinear_tf": True,
        },
        model_params={"max_depth": 30, "random_state": 42, "min_samples_split": 5},
        param_grid={"max_depth": [10, 20, 30, None]},
    ),
    "random_forest": ClassicModelConfig(
        name="Random Forest",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 20000,
            "sublinear_tf": True,
        },
        model_params={"n_estimators": 200, "max_depth": 30, "random_state": 42, "n_jobs": -1, "min_samples_split": 5},
        param_grid={"n_estimators": [100, 200, 300]},
    ),
}

# GPU-accelerated models (optional dependencies)
GPU_MODEL_CONFIGS = {}

try:
    import xgboost as xgb
    GPU_MODEL_CONFIGS["xgboost"] = ClassicModelConfig(
        name="XGBoost",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 30000,
            "sublinear_tf": True,
        },
        model_params={
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "gpu_hist",  # GPU acceleration
            "predictor": "gpu_predictor",
        },
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1, 0.2],
        },
        use_gpu=True,
    )
    logger.info("XGBoost available with GPU support")
except ImportError:
    logger.info("XGBoost not available")

try:
    import lightgbm as lgb
    GPU_MODEL_CONFIGS["lightgbm"] = ClassicModelConfig(
        name="LightGBM",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 30000,
            "sublinear_tf": True,
        },
        model_params={
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
            "device": "gpu",  # GPU acceleration
            "gpu_platform_id": 0,
            "gpu_device_id": 0,
        },
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1, 0.2],
        },
        use_gpu=True,
    )
    logger.info("LightGBM available with GPU support")
except ImportError:
    logger.info("LightGBM not available")

try:
    import catboost as cb
    GPU_MODEL_CONFIGS["catboost"] = ClassicModelConfig(
        name="CatBoost",
        vectorizer_params={
            "ngram_range": (1, 2),
            "min_df": 2,
            "max_features": 30000,
            "sublinear_tf": True,
        },
        model_params={
            "iterations": 200,
            "depth": 6,
            "learning_rate": 0.1,
            "random_state": 42,
            "task_type": "GPU",  # GPU acceleration
            "devices": "0",
            "verbose": False,
        },
        param_grid={
            "iterations": [100, 200],
            "depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1, 0.2],
        },
        use_gpu=True,
    )
    logger.info("CatBoost available with GPU support")
except ImportError:
    logger.info("CatBoost not available")


ALL_MODEL_CONFIGS = {**CLASSIC_MODEL_CONFIGS, **GPU_MODEL_CONFIGS}


class ClassicTextClassifier:
    """Classic text classifier with TF-IDF features."""
    
    def __init__(self, model_key: str, config: Optional[ClassicModelConfig] = None):
        self.model_key = model_key
        self.config = config or ALL_MODEL_CONFIGS[model_key]
        self.vectorizer = None
        self.model = None
        self.best_params = None
        self.classes_ = None
        
    def _create_vectorizer(self):
        """Create TF-IDF vectorizer."""
        params = self.config.vectorizer_params or {}
        return TfidfVectorizer(**params)
        
    def _create_model(self, params: Optional[Dict] = None):
        """Create model instance."""
        model_params = {**self.config.model_params, **(params or {})}
        
        if self.model_key == "naive_bayes":
            return MultinomialNB(**model_params)
        elif self.model_key in ["logistic_regression", "logistic_regression_saga"]:
            return LogisticRegression(**model_params)
        elif self.model_key == "linear_svm":
            return LinearSVC(**model_params)
        elif self.model_key == "sgd_svm":
            return SGDClassifier(**model_params)
        elif self.model_key == "knn":
            return KNeighborsClassifier(**model_params)
        elif self.model_key == "decision_tree":
            return DecisionTreeClassifier(**model_params)
        elif self.model_key == "random_forest":
            return RandomForestClassifier(**model_params)
        elif self.model_key == "xgboost":
            import xgboost as xgb
            return xgb.XGBClassifier(**model_params)
        elif self.model_key == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(**model_params)
        elif self.model_key == "catboost":
            import catboost as cb
            return cb.CatBoostClassifier(**model_params)
        else:
            raise ValueError(f"Unknown model: {self.model_key}")
            
    def fit(self, X_train: List[str], y_train: np.ndarray, 
            X_val: Optional[List[str]] = None, y_val: Optional[np.ndarray] = None,
            tune: bool = True) -> "ClassicTextClassifier":
        """Fit the classifier."""
        # Create and fit vectorizer
        self.vectorizer = self._create_vectorizer()
        X_train_vec = self.vectorizer.fit_transform(X_train)
        
        self.classes_ = np.unique(y_train)
        
        if tune and self.config.param_grid:
            # Hyperparameter tuning on validation set
            if X_val is not None and y_val is not None:
                X_val_vec = self.vectorizer.transform(X_val)
                best_score = -1
                best_params = None
                
                # Grid search
                from itertools import product
                param_names = list(self.config.param_grid.keys())
                param_values = list(self.config.param_grid.values())
                
                for combo in product(*param_values):
                    params = dict(zip(param_names, combo))
                    model = self._create_model(params)
                    model.fit(X_train_vec, y_train)
                    val_pred = model.predict(X_val_vec)
                    score = f1_score(y_val, val_pred, average="macro", zero_division=0)
                    
                    if score > best_score:
                        best_score = score
                        best_params = params
                        
                if best_params:
                    self.best_params = best_params
                    logger.info(f"Best params for {self.config.name}: {best_params} (val macro-F1: {best_score:.4f})")
                    
        # Train final model
        final_params = self.best_params if self.best_params else {}
        self.model = self._create_model(final_params)
        self.model.fit(X_train_vec, y_train)
        
        return self
        
    def predict(self, X: List[str]) -> np.ndarray:
        """Predict labels."""
        X_vec = self.vectorizer.transform(X)
        return self.model.predict(X_vec)
        
    def predict_proba(self, X: List[str]) -> np.ndarray:
        """Predict probabilities."""
        X_vec = self.vectorizer.transform(X)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_vec)
        else:
            # For SVM, use decision function
            from sklearn.preprocessing import MinMaxScaler
            scores = self.model.decision_function(X_vec)
            if scores.ndim == 1:
                scores = scores.reshape(-1, 1)
            scaler = MinMaxScaler()
            return scaler.fit_transform(scores)
            
    def evaluate(self, X: List[str], y: np.ndarray) -> Dict[str, float]:
        """Evaluate on test data."""
        preds = self.predict(X)
        from lane_lab.training.trainer import compute_classification_metrics
        return compute_classification_metrics(y, preds, labels=self.classes_)


def run_classic_baselines(
    train_texts: List[str], train_labels: np.ndarray,
    val_texts: List[str], val_labels: np.ndarray,
    test_texts: List[str], test_labels: np.ndarray,
    models: List[str] = None,
    noise_rates: List[float] = None,
    seeds: List[int] = None,
    tune: bool = True,
) -> pd.DataFrame:
    """Run classic baseline experiments."""
    from lane_lab.data.noise import make_noisy, class_similarity, KINDS
    
    if models is None:
        models = ["naive_bayes", "logistic_regression", "linear_svm"]
    if noise_rates is None:
        noise_rates = [0, 0.1, 0.2, 0.4]
    if seeds is None:
        seeds = [0, 1, 2]
        
    results = []
    
    # Compute similarity matrix for centroid noise
    sim_matrix = class_similarity(train_texts, train_labels, len(np.unique(train_labels)))
    
    for rate in noise_rates:
        for seed in seeds:
            # Apply noise
            noisy_labels, realized_rate = make_noisy(
                train_texts, train_labels, len(np.unique(train_labels)),
                "paper_shuffle", rate, seed
            )
            
            for model_key in models:
                if model_key not in ALL_MODEL_CONFIGS:
                    logger.warning(f"Skipping unknown model: {model_key}")
                    continue
                    
                config = ALL_MODEL_CONFIGS[model_key]
                logger.info(f"Training {config.name} | noise={rate:.1%} | seed={seed}")
                
                clf = ClassicTextClassifier(model_key)
                clf.fit(train_texts, noisy_labels, val_texts, val_labels, tune=tune)
                
                # Evaluate
                test_metrics = clf.evaluate(test_texts, test_labels)
                val_metrics = clf.evaluate(val_texts, val_labels)
                
                results.append({
                    "model": config.name,
                    "model_key": model_key,
                    "noise_rate": rate,
                    "realized_rate": realized_rate,
                    "seed": seed,
                    "val_macro_f1": val_metrics["macro_f1"],
                    "test_macro_f1": test_metrics["macro_f1"],
                    "test_accuracy": test_metrics["accuracy"],
                    "test_weighted_f1": test_metrics["weighted_f1"],
                    "best_params": str(clf.best_params),
                })
                
    return pd.DataFrame(results)


def get_available_models() -> Dict[str, str]:
    """Get dictionary of available models."""
    return {k: v.name for k, v in ALL_MODEL_CONFIGS.items()}