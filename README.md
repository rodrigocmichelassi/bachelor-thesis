## Bridging Text and Retinal Imaging: A Multimodal Search Approach

This project describes how to use CLIP and SIGLIP for retinal image-text alignment.

In this document, we intend to describe how to properly execute the scripts, what each of them do and use them for model training and image-searching from natural language.

### Data Generation

`./src/notebooks/data-generation.ipynb`: This notebook is responsible for the analysis on the BRSET dataset, its data distribution regarding several signals we have for the dataset and defining how to generate the captions for each image.

`./scripts/data-generation.py` generates captions for the BRSET dataset.
- Prepare Dataframe: gather signals from the BRSET dataset and the YOLO models for Optic Disc and Macula detection, and generate a `.csv` file with annotations for the data.
- Generate Captions: use the `.csv` file prepared in the previous mode, together with a local LLM, to generate captions for each image. In this dataset, we leverage three possible types of captions:
  - Anatomy captions: focus on the disposal of the Optic Disc and Macula within the image.
  - Quality captions: whether the image has a focus/illumination issue.
  - Disease captions: whether the retina is healthy or present a specific disease.
- Class Captions: use the `.csv` file prepared in the first execution mode, with the CLIP ensemble technique, to generate 3 captions that describe if the retinal image is healthy or contains any disease. These captions are simpler, used for classification tasks.
     
To prepare the dataframe, plot distributions, and generate retrieval captions, run the following command from the repository root.

```sh
python scripts/data-generation.py --prepare_df --plot_distributions --caption_mode retrieval
```

Omit `--prepare_df` to reuse the prepared dataframe. Include `--plot_distributions` alongside `--prepare_df` to plot distributions. Use `--caption_mode classification` to generate classification captions or `--caption_mode retrieval_full_caption` to generate combined retrieval captions.

To evaluate a saved classifier, run `python main.py --evaluate_classifier` with the checkpoint's training options.
