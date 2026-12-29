# Well-Log Correlation with a Small Transformer

Given measurements from two wells, find which depth in well A matches each depth in well B, or say that there is no match. The model is a Transformer with 80,321 parameters, trained from scratch on a CPU.

Course project for MATH482 at Boğaziçi University (Kaggle in-class competition).

## Result in short

**The final model barely beats a trivial baseline on validation, and does not beat it on the public leaderboard.** The value of this project is in the controlled experiments and the analysis of why the model fails.

| Error in metres, lower is better | Validation (60 pairs) | Public leaderboard |
|---|---|---|
| Always answer "no match" | 4.021 | 3.720 |
| Final model | 3.997 | 3.808 |

## Approach

- **Preprocessing:** both wells are resampled to a common 0.3048 m grid, each curve is scaled per well, and missing curves are flagged.
- **Model:** a shared 2-layer Transformer encoder reads both wells. Dot-product scores then compare every B sample with every A sample, plus a learned "no match" option.
- **Decision rule:** predict a depth only when its expected benefit clearly outweighs the probability of "no match".
- **Validation:** 60 of the 300 pairs are held out. No well appears on both sides of the split.

## What the experiments showed

| Idea | Validation error (m) | Outcome |
|---|---|---|
| Baseline | 4.050 | |
| Position-in-well channel | 4.062 | No gain |
| Longer attention range | 4.113 | No gain |
| Synthetic training pairs | 4.311 | Clearly worse |
| Relative-depth prior | 4.070 ± 0.043 (3 seeds) | No gain |
| **Prior + convolution over the score matrix** | **3.915 ± 0.087 (3 seeds)** | Best architecture change |
| Smaller model, more dropout | 4.182 | Worse |

Single-seed differences are only indicative. This table uses a less strict decision threshold than the final model. A convolution model scored 3.862 on the public leaderboard, worse than the simpler model that was selected.

## Why it struggles

![Shift profile](figures/shift_profile.png)

Similar rock layers repeat about every 10 m. The model often recognises the right *type* of layer but picks the wrong repetition. With only 240 training pairs it also overfits: training loss keeps falling while validation loss stalls.

![Best and worst pair](figures/best_and_worst_pair.png)

## Run it

The competition data is not included. Put it in a folder named `data/`, containing `train/`, `evaluation/`, `train_labels.csv` and `sample_submission.csv`.

```bash
pip install -r requirements.txt
jupyter notebook well_correlation.ipynb
```

- `TRAIN = True` repeats all experiments and the final training.
- `TRAIN = False` loads the trained weights from `out/` and only regenerates the predictions.

## AI disclosure

Claude (Anthropic) wrote the code in this notebook under my direction. It explained the options for each decision, and I approved them before it proceeded.
