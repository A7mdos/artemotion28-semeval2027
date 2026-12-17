# a7mdos at SemEval-2027 Task 12 (ArtEmotion-28)

Code for our system paper *"a7mdos at SemEval-2027 Task 12: Language-Aware Text Ensembles and Image Experts for Cross-Cultural Emotion in Art"* (Ahmed O. Ibrahim, AIMS South Africa).

[ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) asks how people from 28 language communities react emotionally to the same WikiArt paintings. This repository contains one Kaggle notebook per system for all three subtasks.

## Results (validation set, development phase)

| Subtask | Metric | Official baseline | Ours |
|---|---|---|---|
| ST1 text-only | macro-F1 (higher is better) | 0.550 | **0.589** |
| ST1 multimodal | macro-F1 (higher is better) | 0.535 | **0.596** |
| ST2 | log loss, bits (lower is better) | 0.795 | **0.710** |
| ST3 | cultural contrast (higher is better) | 0.448 | **0.465** |

## Systems

- **ST1** – XLM-R-large and AfroXLMR-large fine-tuned on the captions, combined with separate weights for African and other languages; the multimodal run adds a frozen CLIP ViT-L/14 image expert by late fusion.
- **ST2** – gradient-boosted trees over features pooled from all revealed languages of a painting, plus image-predicted cultural deviations (CLIP ViT-L/14).
- **ST3** – per-language ridge and kernel models of each culture's deviation from the painting average, built on several image encoders (CLIP, SigLIP, LAION CLIP ViT-H/14, DINOv2), combined by greedy ensemble selection.

## Repository layout

```
st1/1_xlmr_text_model.ipynb      fine-tunes XLM-R-large, saves st1_text_model_fp16.pt
st1/2_afroxlmr_text_model.ipynb  fine-tunes AfroXLMR-large, saves st1_afro_model_fp16.pt
st1/3_final_combine.ipynb        combines both models + CLIP image expert, writes the ST1 submission
st2/st2_model.ipynb              ST2 system and submission
st3/st3_model.ipynb              ST3 system and submission
```

## How to run (Kaggle)

Every notebook clones the official task repository (data and images) by itself, so no data upload is needed.

1. Import the notebook on Kaggle (*File → Import Notebook*).
2. Settings: **Accelerator: GPU T4**, **Internet: on**.
3. *Run All*. Submission zips appear in `/kaggle/working`.

For ST1, run the notebooks in order. Save the outputs of notebooks 1 and 2 (*Save Version*), then attach both outputs to notebook 3 with *Add Input*; notebook 3 finds the two `*_fp16.pt` files automatically.

When the test files are in the task repository, the notebooks also write test submissions, trained on train + validation data.

## Data

The data belong to the task organizers and are not redistributed here. Please cite the dataset:

```bibtex
@inproceedings{mohamed-etal-2024-artelingo28,
    title     = {No Culture Left Behind: ArtELingo-28, a Benchmark of WikiArt with Captions in 28 Languages},
    author    = {Mohamed, Youssef and Li, Runjia and Ahmad, Ibrahim Said and Haydarov, Kilichbek and Torr, Philip and Church, Kenneth and Elhoseiny, Mohamed},
    booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
    year      = {2024},
    pages     = {20939--20962}
}
```
