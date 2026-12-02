#!/usr/bin/env python3
"""Opt-in v2 four-GPU training with recomputed predicate-question chunks.

Original trainers, model definition, data, loss and checkpoint layout unchanged.
"""
import importlib.util
import os
from pathlib import Path
from planning_dataset.potential_v2_data import load_split
from planning_dataset.chunked_potential import ChunkedKevPotentialModel


def main():
    source=Path(__file__).with_name('train_potential_distributed.py')
    spec=importlib.util.spec_from_file_location('_private_v2_chunked_trainer',source)
    implementation=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    implementation.load_split=load_split
    implementation.KevPotentialModel=ChunkedKevPotentialModel
    original_read=implementation.read_config
    def read_config(path):
        c=original_read(path)
        # In-memory execution metadata only: files are not edited. Strict
        # distributed resume will reject a changed chunk size/RNG schedule.
        c['execution']=dict(predicate_chunk_size=int(os.environ.get('KEV_PREDICATE_CHUNK_SIZE','4')),
                            whole_chunk_checkpointing=True)
        return c
    implementation.read_config=read_config
    if int(os.environ.get('RANK','0'))==0:
        print('Predicate question chunk size: '+os.environ.get('KEV_PREDICATE_CHUNK_SIZE','4')+
              '; whole-chunk activation checkpointing enabled',flush=True)
    implementation.main()


if __name__=='__main__':main()
