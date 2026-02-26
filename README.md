# Anonymous Code Release

This repository contains the implementation used for the paper submission.

## Repository Structure

- `mcr_steer/`: source code, experiment entrypoints, and scripts

## Environment

- Python 3.10+
- CUDA-capable GPU (optional)

Install dependencies:

```bash
pip install -r mcr_steer/requirements.txt
```

## Quick Start

Run from repository root:

```bash
python -m mcr_steer --model <MODEL_NAME_OR_PATH> --dataset synthetic --phases 1,2,3
```

Example with script:

```bash
MODEL_NAME_OR_PATH=<MODEL_NAME_OR_PATH> bash mcr_steer/run_exp1.sh
```

## Notes for Reproducibility

- Provide your own model identifier/path via `--model` or `MODEL_NAME_OR_PATH`.
- Output files are written to `./outputs/` by default.

## License

Add your project license here (e.g., MIT).
