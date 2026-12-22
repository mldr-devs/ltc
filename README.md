# Learning to communicate

## Docker

The image holds only the environment (Python 3.12, JAX with CUDA, PySR with Julia). The repo is mounted at `/workspace`, so code, outputs and `.git` stay on the host; use git on the host.

### Setup

Requires Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Build the image from the repo root:

```bash
docker compose build
```

Rebuild the same way after `pyproject.toml` change.

### Usage

```bash
docker compose run --rm ltc                    # shell in /workspace
docker compose run --rm ltc make               # or a single command
docker compose run --rm ltc python -m unittest
```

For long runs use `tmux` on the host or `docker compose run -d`. Do not `pip install` inside the container.
