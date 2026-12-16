# Run with Docker

Choose [Docker on CPU](#docker-on-cpu) or [Docker on NVIDIA GPUs](#docker-on-nvidia-gpus). For Apple GPU acceleration, use [native Python on macOS](README.md#macos-and-linux).

Use Git and Docker with Linux containers. Run **one** example in a macOS or Linux terminal. Already in a current checkout of `main`? Skip the first two lines.

## Docker on CPU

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

## Docker on NVIDIA GPUs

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
