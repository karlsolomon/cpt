#!/bin/bash
accelerate launch --config_file ~/.cache/huggingface/accelerate/default_config.yaml train.py
