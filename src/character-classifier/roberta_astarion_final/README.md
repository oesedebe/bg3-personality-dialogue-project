# Final RoBERTa Character Classifier

This directory contains the configuration and tokenizer files for the fine-tuned RoBERTa binary character
classifier used to distinguish Astarion dialogue from other companion dialogue.

## Model files

- `config.json`: Model configuration.
- `tokenizer.json`: Saved tokenizer.
- `tokenizer_config.json`: Tokenizer configuration.
- `model.safetensors`: Trained model weights (475 MB).

## Model weights

Due to GitHub's file size limitations, the trained model weights are stored separately in Google Drive.

Download model weights: https://drive.google.com/file/d/1JNujPMNkMMvJfGCDPdXcmy4sowi6Vq8-/view?usp=sharing

Download `model.safetensors` and place it alongside the three JSON files before loading the model.

## Classification labels

- 0: Other
- 1: Astarion

## Evaluation

The final trained classifier is used to evaluate generated dialogue across all personality source conditions 
and the control condition. The same model, preprocessing procedure, and tokenization settings are used across 
conditions.
