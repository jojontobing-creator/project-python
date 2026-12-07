"""Preprocessing pipeline schemas."""
from typing import List, Optional
from pydantic import BaseModel, Field


class CleaningRequest(BaseModel):
    dataset_id: int
    missing_strategy: str = Field(default="drop")  # drop, mean, median, zero
    drop_duplicates: bool = True


class EncodingRequest(BaseModel):
    dataset_id: int
    target_encoding: str = Field(default="label")  # label, bipolar, onehot, none


class ScalingRequest(BaseModel):
    dataset_id: int
    scaler_type: str = Field(default="zscore")  # none, minmax_01, minmax_11, zscore
    train_ratio: float = Field(default=0.8, ge=0.5, le=0.95)
    random_seed: int = 42


class SplittingRequest(BaseModel):
    dataset_id: int
    train_ratio: float = Field(default=0.7, ge=0.4, le=0.9)
    val_ratio: float = Field(default=0.15, ge=0.0, le=0.4)
    test_ratio: float = Field(default=0.15, ge=0.05, le=0.5)
    stratify: bool = True
    random_seed: int = 42
