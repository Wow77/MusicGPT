# MusicGPT Final

We trained nanoGPT models to continue piano performances. The models learn to predict the next REMI token from MIDI data. Notebooks `01`–`04` train and evaluate a 5M-parameter baseline; `05` and `06` train a 26M-parameter model with a longer context and compare the two, with listening examples.

## Reproduce the experiment

Open the notebooks from the repository root and run them in order using the same Python kernel. The results below come from an NVIDIA L4 with Python 3.10 and PyTorch 2.5.1 (CUDA 12.1). With PyTorch installed for your device, install the remaining Python dependencies:

```bash
python -m pip install numpy matplotlib ipykernel miditok==3.1.1 symusic==0.6.0 imageio-ffmpeg
```

| Notebook | What it does |
|---|---|
| [01 · Data and model setup](01_download_data_and_model_en.ipynb) | Downloads MAESTRO v3.0.0 MIDI and the nanoGPT model code, then saves the randomly initialized model. |
| [02 · Prepare REMI tokens](02_prepare_tokens_en.ipynb) | Encodes each performance and saves token files and piece manifests using the official train, validation, and test splits. |
| [03 · Train the model](03_train_mha_en.ipynb) | Trains the multi-head attention baseline for 10,000 optimizer updates using 1,024-token windows sampled within individual performances. Saves the checkpoint with the lowest validation loss as `out/mha/best.pt`. |
| [04 · Evaluate and listen](04_evaluate_en.ipynb) | Compares both checkpoints on the full test split, then generates continuations from the same three piano openings. |
| [05 · Train a larger model](05_train_large_en.ipynb) | Trains a 26M-parameter model with a 2,048-token context for 10,000 updates of 65,536 tokens. Each training window is transposed to a random key and its dynamics varied slightly. Saves the checkpoint with the lowest validation loss as `out/large/best.pt`. |
| [06 · Compare and listen](06_evaluate_compare_en.ipynb) | Compares the baseline and the larger model on the full test split, chooses sampling settings on validation prompts, and continues 24 test openings of 16 seconds for 30 seconds. Renders listening examples with a grand-piano SoundFont. |

The notebooks recreate the data, model weights, and evaluation files under `data/`, `model/`, and `out/`. Start from `01` on a fresh checkout. Notebooks `05` and `06` need a CUDA GPU; on an NVIDIA L4, `05` takes about two hours and `06` about half an hour. Run `05` once with `smoke_test = True` first: it trains for 60 updates and prints the expected duration of the full run.

## Results

### Test loss

We evaluated every checkpoint on the 177 held-out performances of the test split. Each target token contributes once to the test loss.

| Checkpoint | Parameters | Context | Test loss | Test perplexity |
|---|---:|---:|---:|---:|
| Random initialization | 5.1M | 1,024 | 5.9947 | 401.31 |
| Baseline after 10,000 updates (`03`) | 5.1M | 1,024 | 1.7812 | 5.94 |
| Larger model after 10,000 updates (`05`) | 26.4M | 2,048 | 1.4518 | 4.27 |
| Larger model, evaluated with 1,024 tokens of context | 26.4M | 1,024 | 1.4672 | 4.34 |

The larger model has a lower test loss than the baseline on all 177 test performances. Evaluated with the baseline's 1,024-token context, it loses only 0.015 of its 0.329 advantage, so most of the gain comes from model size, the larger training budget, and augmentation rather than from the longer context.

Its training took 1.4 hours on the L4 at about 135,000 tokens per second. The best validation loss was 1.5664 (perplexity 4.79) after 9,500 updates, against 1.8674 (6.47) for the baseline after 9,750 updates. Validation loss had almost stopped improving at the end of the run. The training curves are in `05` and in `out/large/training_curves.png`.

### Generated continuations

`06` continues the first eight bars (16 seconds) of 24 test performances for 60 beats (30 seconds), with four samples per opening and model. Each model uses the sampling setting closest to the real music on six validation openings: temperature 1.0 with top-k 20 for the baseline, and temperature 0.9 with top-k 20 for the larger model. Values are means over 96 samples per model and the 24 real continuations.

| Measure | Baseline | Larger model | Real continuation |
|---|---:|---:|---:|
| Pitch entropy (bits) | 4.44 | 4.29 | 4.75 |
| Polyphony rate | 49.3% | 42.1% | 54.7% |
| Empty beats | 1.8% | 5.2% | 1.7% |
| Notes per beat | 4.78 | 5.29 | 4.73 |
| Key consistency with the opening | 0.735 | 0.774 | 0.845 |

Key consistency is the cosine similarity between the pitch-class profiles of the opening and the continuation. The larger model stays closer to the key of the opening. It also leaves more silent beats and plays slightly denser and less varied passages than the real music. Summed over all five measures, the baseline's samples are slightly closer to the real continuations (normalized distance 1.00 against 1.19). The lower test loss therefore does not carry over to every property of freely sampled music.

In `04`, the initial model produced at most one note per continuation for the three openings, while all three continuations from the trained baseline contained notes. Their average polyphony rate was 45.6%, against 53.9% for the original passages.

## Audio demo

The last section of `06` plays four test openings, each followed by a baseline continuation, a continuation from the larger model, and the real continuation, with a piano roll of all three. These are the first four openings of a seeded shuffle, not picked by hand. Each model generated eight continuations per opening, and we kept the one with the highest key consistency among those without an empty beat (or the highest overall if all eight had one). The rule never looks at the real continuation and is the same for both models. The MP3 and MIDI files are under `out/compare/showcase/`.

`06` renders the audio with FluidSynth and the Salamander Grand Piano SoundFont, which it downloads with a pinned checksum. The final section of `04` contains the baseline's earlier listening examples, rendered with a General MIDI piano. GitHub's notebook preview may omit the audio players; open the notebooks in Jupyter or VS Code to listen.

## Sources

- [MAESTRO v3.0.0](https://magenta.withgoogle.com/datasets/maestro) — Hawthorne et al., *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019. The dataset is licensed under CC BY-NC-SA 4.0.
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy, MIT license.
- [Salamander Grand Piano V3](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) — samples by Alexander Holm, SoundFont by FreePats, licensed under CC BY 3.0.
