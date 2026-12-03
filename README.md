# MusicGPT Final

We trained a small nanoGPT model to continue piano performances. The model learns to predict the next REMI token from MIDI data. We compare its predictions and generated continuations before and after training.

## Reproduce the experiment

Open the notebooks from the repository root and run them in order using the same Python kernel. We used Python 3.12 and PyTorch 2.8 with CUDA. With PyTorch installed for your device, install the remaining Python dependencies:

```bash
python -m pip install numpy matplotlib ipykernel miditok==3.1.1 symusic==0.6.0
```

| Notebook | What it does |
|---|---|
| [01 · Data and model setup](01_download_data_and_model_en.ipynb) | Downloads MAESTRO v3.0.0 MIDI and the nanoGPT model code, then saves the randomly initialized model. |
| [02 · Prepare REMI tokens](02_prepare_tokens_en.ipynb) | Encodes each performance and saves token files and piece manifests using the official train, validation, and test splits. |
| [03 · Train the model](03_train_mha_en.ipynb) | Trains the multi-head attention baseline for 10,000 optimizer updates using 1,024-token windows sampled within individual performances. Saves the checkpoint with the lowest validation loss as `out/mha/best.pt`. |
| [04 · Evaluate and listen](04_evaluate_en.ipynb) | Compares both checkpoints on the full test split, then generates continuations from the same three piano openings. |

The notebooks recreate the data, model weights, and evaluation files under `data/`, `model/`, and `out/`. Start from `01` on a fresh checkout.

## Results

We evaluated the two checkpoints on 177 held-out performances. Each target token contributes once to the test loss.

| Checkpoint | Test loss | Test perplexity |
|---|---:|---:|
| Random initialization | 5.9947 | 401.31 |
| After 10,000 updates | 1.7746 | 5.90 |

In the same-prompt comparison, one of three continuations from the initial model contained notes. All three continuations from the trained model contained notes. The trained model’s average polyphony rate was 51.6%, close to 53.9% for the original passages in these three examples.

## Audio demo

The final section of `04` includes the shared opening, the two model continuations, the original continuation, and two previews that let you hear how the trained and original continuations follow the opening. GitHub’s notebook preview may omit the audio players. Open the notebook in Jupyter or VS Code to listen, or render the WAV files under `out/evaluation/`. The audio cells require FluidSynth and a piano SoundFont. The notebook includes an optional Ubuntu installation cell.

## Sources

- [MAESTRO v3.0.0](https://magenta.withgoogle.com/datasets/maestro) — Hawthorne et al., *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*, ICLR 2019. The dataset is licensed under CC BY-NC-SA 4.0.
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy, MIT license.
