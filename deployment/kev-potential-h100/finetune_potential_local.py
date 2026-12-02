#!/usr/bin/env python3
"""YAML launcher for the separate potential trainer; paths relative to cwd.

Adapted from finetune_local.py's configuration/launch workflow. Conversion,
classification, calibration, merging and random splitting are bypassed.
"""
from train_potential import main
if __name__ == '__main__': main()
