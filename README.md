# AVDCNN Paper Reproduction

This project is a working starter reproduction for:

Audio-Visual Speech Enhancement Using Multimodal Deep Convolutional Neural Networks

The current implementation is an MVP reproduction. It keeps the paper's AVDCNN
late-fusion structure, but uses a practical output setup for the first runnable
pipeline:

- audio input: normalized noisy log-power spectrum context, `[T, 257, 5]`
- visual input: mouth crop context, `[T, 16, 24, 3, 5]`
- audio target: clean center-frame log-power spectrum normalized with the
  noisy utterance mean/std, `[T, 257]`
- visual target: center mouth image flattened to `[T, 1152]`
- loss: `audio_mse + visual_loss_weight * visual_mse`

The paper table uses `FCa3=600` and `FCv3=1500`; this MVP uses `257` and
`1152` so the speech spectrum and mouth target are directly trainable.

## Project Layout

```text
configs/
  avdcnn.yaml
src/avdcnn/
  data.py
  enhance.py
  evaluate.py
  losses.py
  model.py
  plot_history.py
  prepare_tmsv.py
  preprocess.py
  train.py
  utils.py
tests/
  test_shapes.py
Data/
  raw TMSV files
generated/
  generated features, manifests, metrics, plots, enhanced wav files
checkpoints/
  trained AVDCNN and ADCNN checkpoints
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH='src'
```

If you do not use a virtual environment, still set:

```powershell
$env:PYTHONPATH='src'
```

## Smoke Test

```powershell
python -m pytest
```

## Streamlit Control Panel

Start the one-click experiment dashboard:

```powershell
$env:PYTHONPATH='src'
streamlit run src/avdcnn/dashboard.py
```

The dashboard can:

- preprocess TMSV data with adjustable speaker/limit/SNR settings
- edit common training hyperparameters
- train ADCNN and AVDCNN
- batch-evaluate both models
- display summary metrics and loss curves

## Prepare Data

Generate a small SP01 feature set and train/valid/test manifests:

```powershell
python -m avdcnn.prepare_tmsv --data-root Data --output-dir generated --speakers SP01 --limit 10 --snr-db 0 --mouth-crop auto --overwrite
```

Notes:

- `--mouth-crop auto` uses MediaPipe Face Mesh if `mediapipe` is installed.
- If MediaPipe is not installed, the script falls back to a fixed lower-face crop.
- Remove `--limit 10` to process all available utterances for the selected speakers.

Expected generated feature shapes:

- `*_noisy_audio.npy`: `[T, 257, 5]`
- `*_clean_audio.npy`: `[T, 257]`, clean log-power normalized by the
  corresponding noisy utterance mean/std
- `*_visual.npy`: `[T, 16, 24, 3, 5]`
- `*_visual_target.npy`: `[T, 1152]`

## Train

Train AVDCNN:

```powershell
python -m avdcnn.train --config configs/avdcnn.yaml --train-manifest generated/manifests/train.jsonl --valid-manifest generated/manifests/valid.jsonl --model avdcnn
```

Train ADCNN audio-only baseline:

```powershell
python -m avdcnn.train --config configs/avdcnn.yaml --train-manifest generated/manifests/train.jsonl --valid-manifest generated/manifests/valid.jsonl --model adcnn
```

Outputs:

- `checkpoints/avdcnn/avdcnn_epoch_*.pt`
- `checkpoints/adcnn/adcnn_epoch_*.pt`
- `checkpoints/avdcnn/history.csv`
- `checkpoints/adcnn/history.csv`

## Enhance

Run AVDCNN enhancement on the test manifest:

```powershell
python -m avdcnn.enhance --checkpoint checkpoints/avdcnn/avdcnn_epoch_010.pt --manifest-record generated/manifests/test.jsonl --output generated/avdcnn_enhanced_test.npy --wav-output generated/avdcnn_enhanced_test.wav
```

Run ADCNN enhancement on the same test record:

```powershell
python -m avdcnn.enhance --checkpoint checkpoints/adcnn/adcnn_epoch_010.pt --manifest-record generated/manifests/test.jsonl --output generated/adcnn_enhanced_test.npy --wav-output generated/adcnn_enhanced_test.wav
```

## Evaluate

Batch-evaluate the whole SP01 test manifest with both ADCNN and AVDCNN:

```powershell
python -m avdcnn.batch_evaluate --manifest generated_sp01/manifests/test.jsonl --adcnn-checkpoint checkpoints/adcnn/adcnn_epoch_010.pt --avdcnn-checkpoint checkpoints/avdcnn/avdcnn_epoch_010.pt --output-dir generated_sp01/eval
```

Batch evaluation outputs:

- `generated_sp01/eval/per_utterance_metrics.csv`
- `generated_sp01/eval/summary_metrics.csv`
- `generated_sp01/eval/*_adcnn.npy` and `*_avdcnn.npy`
- `generated_sp01/eval/*_adcnn.wav` and `*_avdcnn.wav`

Evaluate AVDCNN:

```powershell
python -m avdcnn.evaluate --manifest-record generated/manifests/test.jsonl --enhanced-wav generated/avdcnn_enhanced_test.wav --enhanced-spectrum generated/avdcnn_enhanced_test.npy --output-csv generated/avdcnn_metrics.csv --plot-output generated/avdcnn_spectrogram_compare.png
```

Evaluate ADCNN:

```powershell
python -m avdcnn.evaluate --manifest-record generated/manifests/test.jsonl --enhanced-wav generated/adcnn_enhanced_test.wav --enhanced-spectrum generated/adcnn_enhanced_test.npy --output-csv generated/adcnn_metrics.csv --plot-output generated/adcnn_spectrogram_compare.png
```

Current metrics include:

- noisy SI-SDR
- enhanced SI-SDR
- noisy waveform MSE
- enhanced waveform MSE
- enhanced log-spectrum MSE

## Plot Loss Curves

```powershell
python -m avdcnn.plot_history --history checkpoints/avdcnn/history.csv --output generated/avdcnn_loss_curve.png
python -m avdcnn.plot_history --history checkpoints/adcnn/history.csv --output generated/adcnn_loss_curve.png
```

## Inspect Outputs

Inspect enhanced spectrum shape:

```powershell
python -c "import numpy as np; x=np.load('generated/avdcnn_enhanced_test.npy'); print(x.shape)"
```

Inspect enhanced wav:

```powershell
python -c "import soundfile as sf; y,sr=sf.read('generated/avdcnn_enhanced_test.wav'); print(y.shape, sr, len(y)/sr)"
```

List checkpoints:

```powershell
Get-ChildItem checkpoints -Recurse -Filter *.pt
```

Inspect checkpoint keys:

```powershell
python -c "import torch; ckpt=torch.load('checkpoints/avdcnn/avdcnn_epoch_010.pt', map_location='cpu'); print(ckpt.keys())"
```

Inspect checkpoint epoch and losses:

```powershell
python -c "import torch; ckpt=torch.load('checkpoints/avdcnn/avdcnn_epoch_010.pt', map_location='cpu'); print(ckpt['epoch']); print(ckpt['train_loss']); print(ckpt['valid_loss'])"
```

Inspect model parameter names and shapes:

```powershell
python -c "import torch; ckpt=torch.load('checkpoints/avdcnn/avdcnn_epoch_010.pt', map_location='cpu'); [print(k, v.shape) for k,v in ckpt['model'].items()]"
```

Inspect one parameter tensor:

```powershell
python -c "import torch; ckpt=torch.load('checkpoints/avdcnn/avdcnn_epoch_010.pt', map_location='cpu'); print(ckpt['model']['audio_head.weight'])"
```

## Files And Directories

Root files:

- `Audio-Visual_Speech_Enhancement_Using_Multimodal_Deep_Convolutional_Neural_Networks.pdf`: target paper.
- `README.md`: project notes, commands, and workflow.
- `requirements.txt`: Python dependencies.
- `任务表.txt`: reproduction task checklist.
- `fig.txt`: notes explaining the starter framework.

Directories:

- `configs/`: experiment and model configuration.
- `src/`: Python source root.
- `tests/`: pytest tests.
- `Data/`: raw TMSV dataset files.
- `generated/`: generated features, manifests, metrics, plots, and enhanced audio.
- `checkpoints/`: trained PyTorch checkpoint files.
- `.pytest_cache/`: pytest cache, safe to ignore.

Key config file:

- `configs/avdcnn.yaml`: preprocessing settings, AVDCNN dimensions, layer sizes, and training hyperparameters.

Source files in `src/avdcnn/`:

- `__init__.py`: package exports.
- `model.py`: AVDCNN and ADCNN model definitions.
- `data.py`: JSONL manifest dataset and batch collation.
- `preprocess.py`: STFT, log-power spectrum, normalization, context frames, mouth resize, and waveform reconstruction helpers.
- `prepare_tmsv.py`: converts raw TMSV wav/mp4 files into `.npy` features, wav references, phase/stat files, and manifests; uses MediaPipe when available and falls back to fixed lower-face crops.
- `train.py`: training entrypoint for AVDCNN and ADCNN; saves checkpoints and `history.csv`.
- `enhance.py`: inference entrypoint that saves enhanced `.npy` spectra and optional `.wav` audio for AVDCNN or ADCNN checkpoints.
- `evaluate.py`: computes SI-SDR, waveform MSE, log-spectrum MSE, and saves spectrogram comparison plots.
- `batch_evaluate.py`: runs ADCNN and AVDCNN on every test manifest record and writes per-utterance and mean metrics.
- `plot_history.py`: plots training and validation loss curves from `history.csv`.
- `dashboard.py`: Streamlit control panel for one-click preprocessing, training, evaluation, and quick hyperparameter changes.
- `losses.py`: multitask MSE loss.
- `utils.py`: YAML loading and reproducibility helpers.

Test files:

- `tests/test_shapes.py`: checks AVDCNN and ADCNN forward-output shapes.

Raw data files:

- `Data/README.txt`: TMSV dataset description.
- `Data/tmhint.txt`: sentence script.
- `Data/misread_label.txt`: misread utterance labels.
- `Data/SP01-.../SP01/audio/`: SP01 clean wav files.
- `Data/SP01-.../SP01/video/`: SP01 mp4 video files.
- `Data/SP01-.../SP01/SP01_read.txt`: SP01 read text.
- `Data/*.zip`: downloaded speaker archives.

Generated files:

- `generated/features/*_noisy_audio.npy`: noisy audio input, `[T, 257, 5]`.
- `generated/features/*_clean_audio.npy`: clean audio target, `[T, 257]`.
- `generated/features/*_visual.npy`: visual input, `[T, 16, 24, 3, 5]`.
- `generated/features/*_visual_target.npy`: center mouth-image target, `[T, 1152]`.
- `generated/features/*_noisy_phase.npy`: noisy STFT phase for wav reconstruction.
- `generated/features/*_noisy_log_mean.npy` and `*_noisy_log_std.npy`: noisy normalization stats used for model input, clean target normalization, and inverse transform.
- `generated/features/*_clean_log_mean.npy` and `*_clean_log_std.npy`: clean normalization stats saved for diagnostics.
- `generated/features/*_noisy.wav`: generated noisy speech.
- `generated/features/*_clean.wav`: clean reference speech.
- `generated/manifests/train.jsonl`: training manifest.
- `generated/manifests/valid.jsonl`: validation manifest.
- `generated/manifests/test.jsonl`: test manifest.
- `generated/avdcnn_enhanced_test.npy` and `generated/adcnn_enhanced_test.npy`: enhanced test spectra.
- `generated/avdcnn_enhanced_test.wav` and `generated/adcnn_enhanced_test.wav`: reconstructed enhanced test audio.
- `generated/*_metrics.csv`: evaluation metrics.
- `generated_sp01/eval/summary_metrics.csv`: mean Noisy/ADCNN/AVDCNN test metrics for the SP01 test split.
- `generated_sp01/eval/per_utterance_metrics.csv`: per-utterance SP01 test metrics.
- `generated/*_spectrogram_compare.png`: noisy/enhanced/clean spectrogram comparison plots.
- `generated/*_loss_curve.png`: training and validation loss curves.

Checkpoint files:

- `checkpoints/avdcnn/avdcnn_epoch_*.pt`: AVDCNN checkpoints containing `epoch`, `model_type`, `model`, `config`, `train_loss`, and `valid_loss`.
- `checkpoints/adcnn/adcnn_epoch_*.pt`: ADCNN audio-only baseline checkpoints.
- `checkpoints/*/history.csv`: per-epoch training and validation losses.

## Current Caveats

- The current sample run uses only 10 utterances, so the metrics are pipeline checks, not final paper results.
- MediaPipe mouth landmarks are optional. Without `mediapipe`, the preprocessor uses a fixed lower-face crop.
- PESQ and STOI are not included by default because they require extra packages and installation steps; SI-SDR and MSE are available now.
- If features are regenerated after changing the audio target definition, retrain ADCNN/AVDCNN before trusting metrics. Old checkpoints were trained against the previous target scale.
- For formal experiments, process more speakers, use real noise datasets, and report Noisy vs ADCNN vs AVDCNN on a larger held-out test set.
