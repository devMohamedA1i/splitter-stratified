"""Stratified/grouped/time-series splitters."""

from .core import group_kfold, stratified_kfold, stratified_split, time_series_folds

__version__ = "0.1.0"
__all__ = ["group_kfold", "stratified_kfold", "stratified_split", "time_series_folds"]
