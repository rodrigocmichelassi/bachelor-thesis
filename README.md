# Multimodal Alignment with CLIP for Text-to-Image Retrieval of Retinal Images

[Read the final project paper (PDF - In Portuguese)](https://vision.ime.usp.br/~rodrigocm/pages/tcc/tese.pdf)

Given a description like “a retinal image with poor focus and the optic disc on the left,” which images match it? We fine-tune CLIP ViT-B/32 with LoRA to search retinal images in the Brazilian Multilabel Ophthalmological Dataset (BRSET) by text. We also train a classifier and compare both tasks with zero-shot CLIP.

## Setup

Follow the [setup guide](requirements.md) to create the Conda environment, configure BRSET and obtain the YOLO weights.

## Generate captions

Start with combined captions, which gave the best retrieval results in our experiments.

```sh
python scripts/data-generation.py --prepare_df --caption_mode retrieval_full_caption
```

`--prepare_df` runs the optic disc and fovea detectors and saves their measurements alongside the BRSET labels in `data/brset_df.csv`. Add `--plot_distributions` to plot the annotations. Once the CSV exists, omit `--prepare_df` to skip detection when generating another caption set.

| `--caption_mode` | What gets written to `data/` | How to use it in `main.py` |
| --- | --- | --- |
| `retrieval_full_caption` | One caption per image covering anatomy, image quality and disease, plus a key grouping images with the same prompt | `--retrieval_mode combined_captions` |
| `retrieval` (default) | Three separate captions per image, saved both as three columns and as three rows | `--retrieval_mode single_row` samples one caption per image during training. `multi_row` uses all three. |
| `classification` | A class label and three template captions per image | `--training_mode classifier` |

## Train and evaluate

These commands use the combined captions generated above. The first evaluates the original CLIP model. The second fine-tunes it and evaluates the saved checkpoint on the test set.

```sh
python main.py --training_mode zero_shot --zero_shot_mode retrieval --retrieval_mode combined_captions
python main.py --training_mode retrieval --retrieval_mode combined_captions --mask_same_group
```

Combined captions allow matches by annotation group or identical tokenized text. `--mask_same_group` keeps those matches from counting as negatives during training. The single-row and multi-row experiments count only the original image as a match. Without arguments, `main.py` trains on `single_row`.

For classification, reuse the prepared annotations and generate the class captions first.

```sh
python scripts/data-generation.py --caption_mode classification
python main.py --training_mode zero_shot --zero_shot_mode classifier
python main.py --training_mode classifier --weight_classes 2
```

Training saves checkpoints under `models/` and plots under `data/plots/`. To retest the classifier above, run `python main.py --evaluate_classifier --weight_classes 2`. Keep the original run settings so the script can find the checkpoint.

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs` | `60` | Training epochs |
| `--batch_size` | `256` | Batch size for training and evaluation |
| `--lr`, `--l2` | `1e-4`, `0.0` | Learning rate and weight decay |
| `--seed` | `42` | Random seed for data splits and training |
| `--gpu` | `0` | CUDA device index for `main.py` |
| `--weight_classes` | `0` | Classifier only. Use `0` for equal weights, `1` for inverse frequency or `2` for its square root. |
