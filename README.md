# Snore Detection

This project detects snoring sounds in audio recordings with a convolutional neural
network. One-second clips labelled snoring / non-snoring are converted to mel
spectrograms and classified by a small CNN written in PyTorch.

## Project structure

```
├── data/                    # Not versioned, see "Dataset"
│   ├── raw/
│   │   ├── 0/               # Non-snoring audio files
│   │   └── 1/               # Snoring audio files
│   ├── processed/           # dataset.npz (created by the preprocessing step)
│   └── inference/           # Extra recordings to try the model on
├── models/                  # Exported ONNX models (checkpoints are not versioned)
├── docs/                    # Course on deep learning for audio with PyTorch
├── notebooks/               # Data visualisation notebook
├── src/
│   ├── data/
│   │   ├── preprocess.py    # Loading, fixed-length clips, train/validation split
│   │   └── data_manager.py  # PyTorch dataset: mel spectrogram + SpecAugment
│   ├── features/
│   │   └── utils.py         # librosa helpers used by the notebooks
│   ├── models/
│   │   ├── audio_cnn.py     # The reference classifier
│   │   ├── mobile_cnn.py    # Lightweight waveform-in models for smartphones
│   │   ├── registry.py      # Model names
│   │   └── cnn_blocks.py    # Residual, dense and bottleneck blocks
│   ├── config.py            # Paths and random seed
│   ├── train.py             # Training loop
│   ├── export.py            # ONNX export of the mobile models
│   ├── inference.py         # Predictions on audio files
│   ├── plot_history.py      # Learning curves of one or more trainings
│   └── sanity_check.py      # Checks to run before trusting a training
├── tests/                   # Tests of the sanity checks
├── main.py                  # Entry point: preprocess + train in one command
├── modal_app.py             # The same pipeline on a Modal cloud GPU
├── README.md
└── requirements.txt
```

## Dataset

The dataset consists of two folders:

- `data/raw/1/`: 500 snoring audio files, each 1 second long.
- `data/raw/0/`: 500 non-snoring audio files, each 1 second long. These include
  background sounds like a baby crying, a clock ticking, a door opening, etc.

The audio files are not stored in this repository. Download them from Kaggle
([Dataset Link](https://www.kaggle.com/code/mpwolke/snoring-wav/input)) and place the
`0/` and `1/` folders in `data/raw/`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the commands from the project root.

```bash
# Preprocess the raw audio, then train
python main.py

# Or run the two steps separately
python -m src.data.preprocess
python -m src.train --epochs 50 --batch-size 32
```

The main options are `--epochs`, `--batch-size`, `--learning-rate`, `--weight-decay`,
`--early-stopping-patience`, `--sample-rate`, `--duration`, `--n-mels`, `--n-fft` and
`--hop-length`. The best checkpoint is saved to `models/audio_cnn.pth`.

### Training history

Every training also writes `models/<model>_history.json`: the hyperparameters, the
device, and for each epoch the learning rate, the train and validation loss, the
accuracy, precision, recall and F1, and the duration. The same history is stored in the
checkpoint under the `history` key. To draw the learning curves:

```bash
python -m src.plot_history models/mobile_tiny_history.json          # writes a .png next to it
python -m src.plot_history models/modal/*/history.json --output runs.png   # compare runs
```

The dotted line marks the best epoch, the one whose weights were kept. A validation
loss that rises while the train loss keeps falling is the sign of overfitting.

### Mobile models

`--model` selects what is trained: `audio_cnn` (default), `mobile_small` or
`mobile_tiny`. The two mobile models can be exported to ONNX and tried on any audio
file:

```bash
python -m src.train --model mobile_tiny
python -m src.export --model mobile_tiny
python -m src.inference recording.wav --model mobile_tiny
```

The exported models are in `models/`; see [models/README.md](models/README.md) for
their interface and how to call them from an Android app.

### Running on Modal

[Modal](https://modal.com) runs the pipeline on a cloud GPU. `modal_app.py` preprocesses
the data, trains one model, exports it to ONNX if it is a mobile model, and downloads
the results.

```bash
pip install modal
modal setup                                    # once: log in to your Modal account

modal run modal_app.py --upload                # first run: send data/raw, then train
modal run modal_app.py --model mobile_small    # later runs reuse the uploaded data
modal run modal_app.py --model audio_cnn --epochs 30 --learning-rate 0.0005
```

- The dataset and the trained models are kept on a Modal volume named
  `snore-detection-data`, so the audio files are uploaded only once.
- Each run gets its own folder, named after its date (UTC) and model, for example
  `2026-09-19_143012_mobile_tiny/`, with the checkpoint, the ONNX file, `history.json`
  and the learning curves `curves.png`. It is kept on the volume under `/runs/` and
  downloaded to `models/modal/` (not versioned), so no run overwrites another, nor the
  models in `models/`. Use `--output-dir` to change the local folder.
- To list or fetch the runs kept on the volume, from any machine:

  ```bash
  modal volume ls snore-detection-data /runs
  modal volume get snore-detection-data /runs/2026-09-19_143012_mobile_tiny models/modal/
  ```
- The function asks for a T4 GPU, billed by Modal for the seconds used; change
  `gpu="T4"` in `modal_app.py` for another type.
- Options left out keep the defaults of `src/train.py`.

### Sanity checks

Before a long training, or after changing a model, run:

```bash
python -m src.sanity_check                  # every model
python -m src.sanity_check --model mobile_tiny
```

Each model must pass a series of checks, in a few seconds and without training:

| Check               | Hypothesis tested                                          |
|---------------------|------------------------------------------------------------|
| output shape        | one finite logit per example, for any input length         |
| initial loss        | an untrained model is undecided: loss close to log(2)      |
| gradient flow       | every parameter receives a finite, non-zero gradient       |
| numerical gradient  | backpropagation agrees with finite differences             |
| overfit small batch | the model can memorise 16 examples                         |
| eval mode           | predictions are deterministic and independent of the batch |
| gain invariance     | waveform models: the recording level does not matter       |
| silence             | waveform models: all-zero audio gives finite values        |

The command exits with an error if a check fails. A model added to
`src/models/registry.py` is checked automatically. The checks themselves are tested
against models broken on purpose: `python -m pytest`.

## Project workflow

1. **Preprocessing** - each WAV file is resampled to 16 kHz mono, cropped or padded to
   1 second, and the dataset is split 80/20 (stratified) into training and validation
   sets saved in `data/processed/dataset.npz`.
2. **Features** - clips are converted on the fly to 128-band mel spectrograms in dB.
   Frequency and time masking (SpecAugment) are applied to the training set only.
3. **Model** - four convolution blocks (32, 64, 128, 256 channels), global average
   pooling and a small classifier producing one logit (about 1.2 M parameters).
4. **Training** - AdamW with binary cross-entropy, learning rate reduced on plateau,
   early stopping on the validation loss. The weights of the best epoch are saved.

## Results

With the default settings, training stops after 24 epochs and keeps epoch 16:

| Metric (validation, 200 clips) | Value |
|--------------------------------|-------|
| Loss                           | 0.023 |
| Accuracy                       | 0.99  |
| Precision                      | 1.00  |
| Recall                         | 0.98  |
| F1                             | 0.99  |

The mobile models are 34 to 120 times smaller and take the raw waveform as input:

| Model          | Parameters | Validation accuracy | ONNX size |
|----------------|------------|---------------------|-----------|
| `audio_cnn`    | 1 189 153  | 0.99                | -         |
| `mobile_small` | 35 137     | 0.975               | 258 KB    |
| `mobile_tiny`  | 9 889      | 0.98                | 161 KB    |

These numbers come from the validation split, which is also used for early stopping;
there is no separate test set yet. The one-second clips may be cut from the same
recordings, so performance on new recordings is expected to be lower.

## Documentation

The [`docs/`](docs/README.md) folder is a course on deep learning for audio with
PyTorch, written around this code. It has six parts:

1. [From sound to tensors](docs/01-audio-and-tensors.md)
2. [Convolutional networks](docs/02-convolutional-networks.md)
3. [Training](docs/03-training.md)
4. [Evaluation and scientific method](docs/04-evaluation.md)
5. [Deployment](docs/05-deployment.md)
6. [Practice](docs/06-practice.md)

Each section has theory, the matching code of the project, pitfalls and exercises.

---

By Hassan Kajila (lordyhas)
