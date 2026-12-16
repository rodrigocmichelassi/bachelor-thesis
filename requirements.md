# Project setup

We ran the experiments with Python 3.11, PyTorch 2.4 and CUDA 12.4. Generating retrieval captions with Qwen2.5-3B-Instruct requires an NVIDIA GPU.

From the repository root, create the [Conda environment](environment.yaml) and install the project.

```sh
conda env create -f environment.yaml
conda activate retina-clip
python -m pip install -e .
```

## Configure BRSET and the detection models

```sh
cp -n config.example.yaml config.yaml
mkdir -p data models
export HF_HUB_OFFLINE=0 # Allow Qwen and CLIP downloads on first use
```

- In `config.yaml` (see the [example](config.example.yaml)), set `raw_data.dataset_dir` to your BRSET directory. The defaults expect `labels.csv` and an `imgs/` folder there.
- Set `data.images_dir` to the **absolute path** of that same `imgs/` folder so training can read the original JPEGs.
- For data preparation, place `optic-disc-detection.pt` and `fovea-detection.pt` in `models/`. You can [request the YOLO weights by email](mailto:rodrigo.michelassi@usp.br).

Once setup is complete, [generate captions](README.md#generate-captions).
