# curiosity-rl

DreamerV3 world models, and curiosity training for NES Super Mario Bros.

## Install

Sync this project on the machine you are using. That one command installs the PyTorch build for the platform:

```sh
uv sync
```

- macOS: the default PyPI wheel, which includes Metal
- Linux: the CUDA wheel from the PyTorch CUDA 13.2 index
- any other platform: the CPU wheel

## Train

Build the headless MesenCE core once, put a Super Mario Bros `.nes` in the repo (it is gitignored) or pass `--rom`, then:

```sh
uv run python -m curiosity_rl.mario.train
```

Training uses MPS when `torch.backends.mps.is_available()`, otherwise CUDA when `torch.cuda.is_available()`, otherwise CPU. `--device cpu` forces CPU. A CUDA build still runs on CPU when no NVIDIA GPU is present.
