# Run with Docker

## Pull MOOSE 4.0.1 on Linux x86-64

Use the [versioned Docker Hub image](https://hub.docker.com/r/lalithshiyam/moosez/tags?name=4.0.1) on CPU or NVIDIA GPU. Use `latest` to follow the [validated stable image](.github/workflows/promote-docker.yml). Pin `4.0.1` or its digest for repeatable deployments. [Review the upgrade checklist](UPGRADING.md) before replacing 3.2.2 or the early streaming preview.

```sh
docker pull lalithshiyam/moosez:4.0.1
docker run --rm lalithshiyam/moosez:4.0.1 -h
docker image inspect lalithshiyam/moosez:4.0.1 --format '{{index .RepoDigests 0}}'
```

Record the digest from the last command to identify the exact image used for a run.

**Updating an existing service?** Set the image tag to `4.0.1` and recreate the container. Keep your cache mounted at `/usr/local/models`. The image sets `nnUNet_compile=false` to avoid compiler errors on larger GPU batches. GPU streaming stays enabled.

### Try a chest CT

Start in an empty folder with Docker and curl. These commands download the [sample CT](examples/ct/README.md) and run on CPU. For NVIDIA, [set up the driver and toolkit](#docker-on-nvidia-gpus) and add `--gpus all` after `docker run --rm`.

```sh
mkdir -p input results models
curl -fL https://raw.githubusercontent.com/ENHANCE-PET/MOOSE/main/examples/ct/CT_CPTAC_SAR.nii.gz -o input/CT_CPTAC_SAR.nii.gz
docker run --rm \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/results:/output" \
  -v "$PWD/models:/usr/local/models" \
  lalithshiyam/moosez:4.0.1 -i /input -o /output -m clin_ct_organs
```

[Check the output files](README.md#check-your-first-result). Reuse the `models` folder across runs. For your own data, replace the input mount and choose a fresh output folder. [Review the integration checklist](UPGRADING.md#integration-checklist) before switching an existing service.

### Add the 127-label anatomy model to an existing cache

MOOSE 4.0.1 supports `clin_ct_anatomy`. Its weights download on first use. To prepare an offline service, run this once with internet access and a writable cache. Replace `$PWD/models` with the same host directory or named volume your service already mounts.

```sh
docker run --rm -v "$PWD/models:/usr/local/models" \
  lalithshiyam/moosez:4.0.1 -md clin_ct_anatomy
```

Keep the mount at `/usr/local/models`. Inside the container, `MOOSE_MODELS_DIR` defaults to `/usr/local/models/nnunet_trained_models`. The new weights go in `Dataset302_Enhance-PET-1_6k_CT` alongside your existing models. You can mount the cache read-only after downloading all required weights.

Add a **CT Anatomy** job with `-m clin_ct_anatomy` alongside your existing jobs. Use a separate output folder and the label dictionary from each model. For example, the right middle lobe is label 4 in `clin_ct_lungs` and 33 in `clin_ct_anatomy`. [Verify the overlays and statistics](UPGRADING.md#integration-checklist) before switching users over.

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
