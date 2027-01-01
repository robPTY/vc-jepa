# VC-JEPA

**Learning to encode and decode stimulus-driven neural activity through prediction**

<p align="center">
  <a href="https://www.rcaguero.com/blogs/vc-jepa/">Blog Post</a> <em></em>&nbsp;&nbsp;|&nbsp;&nbsp;🤗 <a href="https://huggingface.co/rcagueros/vc-jepa">Hugging Face</a>
</p>

VC-JEPA learns to predict a neural response embedding from an image. The same frozen model supports two tasks: for **decoding**, it ranks candidate images by how closely their predicted embeddings match a recorded response. For **encoding**, a small MLP learns to reconstruct the response from the predicted embedding.

## What's inside

- **TVSD models** (`src/tvsd.py`): Train on macaque V1, V4, and IT recordings, separately or in combination. Use the final DINOv3 block or select a block for each visual area.
- **THINGS-EEG2 models** (`src/eeg2.py`): Train across ten participants with an MLP or CNN neural encoder. Evaluate 200-way image retrieval and predict EEG responses across the full scalp or 17 posterior electrodes.

Both pipelines use frozen DINOv3 ViT-B/16 features and include ridge regression and MLP baselines.

## Getting started

Run these commands from the repository root in a virtual environment.

```bash
python -m pip install -r requirements.txt
python src/tvsd.py --help
python src/eeg2.py --help
```
You will have to handle supplying the neural recordings, as well as the images and a local DINOv3 checkpoint, but this should be straight-forward.