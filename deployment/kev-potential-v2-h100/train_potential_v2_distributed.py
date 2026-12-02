#!/usr/bin/env python3
"""Explicit opt-in v2 four-GPU adapter; never changes the original trainer file.

Loads a PRIVATE module instance of the existing distributed trainer and supplies
only the v2 data loader. Model, constraints, loss and optimizer code are reused.
"""
import importlib.util
from pathlib import Path
from planning_dataset.potential_v2_data import load_split


def main():
    source=Path(__file__).with_name('train_potential_distributed.py')
    spec=importlib.util.spec_from_file_location('_private_v2_distributed_trainer',source)
    implementation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    implementation.load_split=load_split
    implementation.main()


if __name__=='__main__':main()
