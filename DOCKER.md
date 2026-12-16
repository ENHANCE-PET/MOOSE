# Run with Docker

## Pull the preview on Linux x86-64

Use this [tested Docker Hub image](https://hub.docker.com/r/lalithshiyam/moosez/tags?name=preview-fe4ca73) for CPU or NVIDIA GPU. It contains the orientation fix from [`fe4ca73` on `main`](https://github.com/ENHANCE-PET/MOOSE/commit/fe4ca73c628052ef97334e95cbc866998645f4d7). The `3.2.2` image predates the fix. Pin the preview tag in your integration.

```sh
docker pull lalithshiyam/moosez:preview-fe4ca73
docker run --rm lalithshiyam/moosez:preview-fe4ca73 -h
```

Check that the help lists `-i` and `clin_ct_anatomy`. The package can still report 3.2.2. To pin the exact build, use `lalithshiyam/moosez@sha256:ececa1c107f0e768525f01b22271aee9896512b69e905ae308ea45b4e8b2b23e`.

### Try a chest CT

Start in an empty folder with Docker and curl. These commands download the [sample CT](examples/ct/README.md) and run on CPU. For NVIDIA, [set up the driver and toolkit](#docker-on-nvidia-gpus) and add `--gpus all` after `docker run --rm`.

```sh
mkdir -p input results models
curl -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o input/CT_CPTAC_SAR.nii.gz
docker run --rm \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/results:/output" \
  -v "$PWD/models:/usr/local/models" \
  lalithshiyam/moosez:preview-fe4ca73 -i /input -o /output -m clin_ct_organs
```

[Check the output files](README.md#check-your-first-result). Reuse the `models` folder across runs. For your own data, replace the input mount and choose a fresh output folder. [Review the integration checklist](UPGRADING.md#integration-checklist) before switching an existing service.

## Build from source

Choose [Docker on CPU](#docker-on-cpu) or [Docker on NVIDIA GPUs](#docker-on-nvidia-gpus). For Apple GPU acceleration, use [native Python on macOS](README.md#macos-and-linux).

Use Git and Docker with Linux containers. Run **one** example in a macOS or Linux terminal. Already in a current checkout of `main`? Skip the first two lines.

### Docker on CPU

```sh
git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
cd MOOSE
mkdir -p results models
docker build --target source --build-arg CPU_ONLY=1 -t moosez:source-cpu .
docker run --rm \
  -v "$PWD/examples/ct:/input:ro" \
  -v "$PWD/results:/output" \
  -v "$PWD/models:/usr/local/models" \
  moosez:source-cpu -i /input -o /output -m clin_ct_organs
```

### Docker on NVIDIA GPUs

Use a Linux host with a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```sh
git clone --depth 1 https://github.com/ENHANCE-PET/MOOSE.git
cd MOOSE
mkdir -p results models
docker build --target source -t moosez:source .
docker run --rm --gpus all \
  -v "$PWD/examples/ct:/input:ro" \
  -v "$PWD/results:/output" \
  -v "$PWD/models:/usr/local/models" \
  moosez:source -i /input -o /output -m clin_ct_organs
```

[Check the same output files](README.md#check-your-first-result). For NVIDIA, confirm that `accelerator` in `results/MOOSE_information.json` reports `cuda`. Keep the `models` mount to reuse your weights after the container exits.

[Back to the README](README.md)
