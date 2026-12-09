"""Module V sub-package — model training, purged chronological CV, evaluation, and selection."""

from src.module_5.model_training import (
    PurgedChronologicalSplit,
    SUPPORTED_SCORING_METRICS,
    build_model_pipeline,
    build_module5_preprocessor,
    get_default_classifiers,
    get_default_param_grids,
    get_full_param_grids,
    train_baseline_pipelines,
    tune_models_with_grid_search,
)
from src.module_5.model_evaluation import (
    build_comparison_dataframe,
    evaluate_all_pipelines,
    evaluate_pipeline,
    save_evaluation_artifacts,
)
from src.module_5.model_selection import (
    MODULE_5_ARTIFACTS_DIR,
    load_best_model,
    save_best_model_artifacts,
    select_best_model,
    verify_saved_model,
)

__all__ = [
    "PurgedChronologicalSplit",
    "SUPPORTED_SCORING_METRICS",
    "build_model_pipeline",
    "build_module5_preprocessor",
    "get_default_classifiers",
    "get_default_param_grids",
    "get_full_param_grids",
    "train_baseline_pipelines",
    "tune_models_with_grid_search",
    "evaluate_pipeline",
    "evaluate_all_pipelines",
    "build_comparison_dataframe",
    "save_evaluation_artifacts",
    "select_best_model",
    "save_best_model_artifacts",
    "load_best_model",
    "verify_saved_model",
    "MODULE_5_ARTIFACTS_DIR",
]
