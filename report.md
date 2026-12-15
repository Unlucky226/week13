# Project 13: a deep network where boosted trees cannot follow

Every number comes from analysis.ipynb, which runs top to bottom with fixed seeds (about 30 minutes on a 2-core CPU). No pretrained weights are used anywhere: every network is trained from scratch.

## R1: The dataset

**Fashion-MNIST** (Zalando Research, MIT licence) contains 28 x 28 greyscale photos of clothing in 10 classes: T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag and ankle boot.

**The structure, in one sentence:** each feature is the brightness of one pixel, and its position in the 28 x 28 grid matters: neighbouring pixels belong to the same edge, seam or texture, and the same pattern (a collar, a heel, a strap) can appear a few pixels to either side in different photos.

- **Task:** classify the garment.
- **Metric:** accuracy, which is meaningful here because the classes are exactly balanced (1,200 per class in training, 1,000 in test). Macro-F1 and log-loss are reported beside it.
- **Splits:** 12,000 training and 3,000 validation images, drawn stratified (random_state 42) from the 60,000-image training set, plus the official 10,000-image test set, read once.
- **Transforms:** pixel / 255 is fixed, not fitted. The logistic model's scaler sits in a pipeline fitted on the training images only.

## R2: The baselines

All three treat the 784 pixels as an unordered list, and all were tuned on the validation images before any network was trained.

| Baseline | Settings tried | Best validation accuracy |
|---|---|---|
| Majority class | none | 0.100 |
| Logistic regression (standardised pixels) | C = 0.01, 0.1, 1, 10 | 0.851 (C = 0.01) |
| Boosted trees (HistGradientBoosting) | learning rate 0.1 or 0.2, by 15 or 31 leaves; up to 500 rounds, stopping early on 10% of training | **0.877** (lr 0.1, 31 leaves, 50 rounds) |

**The number to beat: 0.877 validation accuracy (boosted trees).** The four boosting settings all landed between 0.870 and 0.877, so the tuning surface was flat. Logistic regression did best with the strongest regularisation, a sign that 784 pixels against 12,000 images overfit easily when each pixel gets its own weight.

## R3: The dense network

784 -> 256 -> 128 -> 10 with ReLU, Adam, batches of 128. Early stopping monitors validation log-loss with a patience of 5 epochs (40 at most) and **restores the best epoch's parameters**. The rate was swept on a log ladder, then swept again after adding dropout 0.3, since regularisation changes the best rate:

| Learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|---|
| No dropout: validation accuracy (best epoch) | 0.860 (39) | 0.865 (21) | **0.873 (16)** | 0.853 (4) | 0.856 (8) | 0.836 (5) |
| Dropout 0.3: validation accuracy (best epoch) | 0.859 (39) | **0.876 (34)** | 0.878 (21) | 0.867 (10) | 0.848 (12) | 0.757 (8) |

Selection was on validation log-loss.
- **Without dropout:** the best rate was 1e-3 (log-loss 0.381).
- **With dropout 0.3:** the best rate moved down to 3e-4 (log-loss 0.362), chosen at epoch 34 with 0.876 accuracy.

So dropout helped the dense network, and its best rate moved by a factor of three. **Even so, the dense network only matches boosted trees** (0.876 against 0.877).

## R4: A network that uses the structure

**The CNN** has two blocks, each a 3 x 3 convolution with ReLU followed by 2 x 2 max-pooling (16 filters, then 32). A 64-unit dense head follows, with dropout 0.3. The input keeps its (1, 28, 28) shape, and the model raises an error if it is given anything else.

**What it assumes:**
- **Locality:** each filter reads only a 3 x 3 patch, so it assumes the useful evidence is local, made of edges, seams and textures. That is true of photographs, where an outline is a run of adjacent pixels that change together.
- **Weight sharing:** the same weights are applied at every position, so it assumes a pattern means the same thing wherever it appears. That holds because the garments are only roughly centred: a collar or a heel lands a few pixels to one side or the other from photo to photo.
- **Pooling** then makes those small shifts matter even less.

**Its own learning-rate ladder:**

| Learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|---|
| Validation accuracy (best epoch) | 0.856 (39) | 0.888 (39) | 0.901 (33) | **0.903 (26)** | 0.885 (13) | 0.855 (13) |

The CNN's best rate, 3e-3, is ten times the dense network's. A shared rate would have handicapped one of them.

**On the test set** (three seeds each, section 6 of the notebook):

| Model | Test accuracy, mean ± sd over 3 seeds | Range | Log-loss |
|---|---|---|---|
| Majority class | 0.100 | | 2.303 |
| Logistic regression | 0.840 | | 0.480 |
| Boosted trees | 0.864 ± 0.004 | 0.860 to 0.868 | 0.399 |
| Dense network | 0.865 ± 0.002 | 0.863 to 0.867 | 0.389 to 0.392 |
| **CNN** | **0.888 ± 0.009** | **0.877 to 0.894** | 0.308 to 0.340 |

- **The CNN beats boosted trees by 2.45 points** (245 more of the 10,000 test images right), and the dense network by 2.3 points.
- **The dense network and boosting are level** (a 0.14-point gap, inside both spreads).
- Macro-F1 follows accuracy within 0.002 for every model.

## R5: Making it train

**First loss:** 2.312 for the dense network and 2.308 for the CNN, against ln(10) = 2.303. Both start at "uniformly unsure", as a correctly initialised 10-class network should.

**Overfitting twenty images:** after 300 full-batch steps the loss is 7.1e-05 for the dense network and 1.4e-04 for the CNN, with 100% training accuracy. Both can memorise, so both are wired correctly.

**The learning-rate sweeps** are the tables in R3 and R4.

**Parameters:**

| Model | Parameters | Per training image |
|---|---|---|
| Logistic regression | 7,850 | 0.65 |
| Dense network | 235,146 | 19.6 |
| CNN | 105,866 | 8.8 |
| of which the convolution filters | 4,800 | 0.40 |
| Boosted trees (tree nodes, not weights) | 30,500 | 2.5 |

The CNN has under half the dense network's parameters. Most of them are in its dense head; all of its feature extraction uses only 4,800 shared weights.

## R6: The explanation

**Did the structure-aware network beat boosting?** Yes. Test accuracy is 0.888 ± 0.009 over three seeds, against 0.864 ± 0.004: 2.45 points, or 245 more images out of 10,000. The margin is 2.6 times the larger seed-to-seed sd, and even the CNN's worst seed (0.877) beats boosting's best (0.868).

**Why this data favours it.**
- **Boosted trees:** every split asks one question about one pixel ("is pixel (12, 7) brighter than 0.4?"). A collar that sits two pixels lower in another photo lights up different pixels, so the trees need separate splits for each position at which the pattern can appear, learned from about 1,200 examples per class.
- **The dense network** has the same problem in another form. Its first layer gives every pixel its own 256 weights, 200,704 in all, so whatever it learns about a pixel at one position teaches it nothing about the pixel next door. Both flat models stall at the same level, 0.864 and 0.865.
- **The CNN:** its first layer is 16 filters of 9 weights (144 numbers), each applied at all 784 positions. So one weight is trained on every 3 x 3 neighbourhood of every image, and an edge detector learned from a collar at row 8 works unchanged at row 10. The whole feature extractor is 4,800 weights, 0.4 per training image, against the dense network's 19.6. Less to learn, more evidence per weight.

**The ablation shows it is the structure, not the network.** Scrambling the pixel positions with one fixed permutation leaves every pixel value intact but destroys adjacency. The CNN then falls from 0.894 to 0.868 on validation, below boosting (0.877). The dense network does not move (0.874 to 0.873), because it never used adjacency.

**Where it still fails:** shirt against T-shirt/top (241 confusions), which differ by details a few pixels wide.

**A rule a reader can use on a new dataset:** expect this advantage when three things hold:
1. neighbouring features measure the same quantity at adjacent positions;
2. the informative pattern can appear at different positions;
3. there are hundreds of features per row.

To test it, scramble the column order with a fixed permutation. If a structure-aware model gets worse and a flat model does not, the structure is real. On an ordinary business table, where column order means nothing, the scrambled score equals the original, and boosting should be expected to win.

## R7: Error analysis and calibration (CNN, seed 0, test set)

**Per-class recall:**

| Shirt | T-shirt/top | Pullover | Coat | Dress | Ankle boot | Sneaker | Trouser | Bag | Sandal |
|---|---|---|---|---|---|---|---|---|---|
| 0.715 | 0.800 | 0.843 | 0.845 | 0.888 | 0.952 | 0.968 | 0.969 | 0.974 | 0.981 |

**The two most-confused classes are T-shirt/top and shirt:** 148 T-shirts were called shirts and 93 shirts were called T-shirts. Next come the upper-body garments among themselves: coat and pullover (74 and 68), and shirt and coat (85 and 61). Footwear and bags are nearly solved. The full 10 x 10 confusion matrix is in the notebook.

**Calibration** (images grouped by the model's confidence in its top class):

| Confidence | Below 0.5 | 0.5 to 0.7 | 0.7 to 0.8 | 0.8 to 0.9 | 0.9 to 0.95 | 0.95 to 0.99 | 0.99 and above |
|---|---|---|---|---|---|---|---|
| Images | 246 | 967 | 527 | 702 | 570 | 1,114 | 5,874 |
| Mean confidence | 0.438 | 0.600 | 0.750 | 0.853 | 0.928 | 0.975 | 0.999 |
| Accuracy | 0.386 | 0.571 | 0.655 | 0.815 | 0.872 | 0.939 | 0.992 |

- **Over-confident everywhere:** every bucket's accuracy is below its confidence, with an expected calibration error of 0.023.
- **Confident errors:** **46 errors were made with more than 99% confidence**, out of 5,874 such predictions and 1,065 errors in all.
- **Beyond the argmax:** the probabilities rank well (39% right below 0.5 confidence, 99.2% right above 0.99), so they can route low-confidence images to a person. They should be recalibrated, for example by temperature scaling on the validation set, before being read as probabilities.

## R8: Reproducibility

**Seeds:**
- the split uses random_state 42;
- the networks use torch seeds 0, 1 and 2, which set initialisation, batch order and dropout;
- the tuning runs use seed 0;
- boosting uses random_state 42 for tuning and 0, 1 and 2 for the seed runs;
- logistic regression is deterministic.

**Saved model:** cnn_model.pt (417 KB, the seed-0 CNN's state_dict). model.py holds the architecture, the fixed preprocessing and the class names, and model_card.json records the settings. A model rebuilt from the file gives **identical probabilities on all 10,000 test images**, asserted in the notebook. There is no fitted scaler that could be forgotten.

**Three seeds:** CNN 0.888 ± 0.009, boosting 0.864 ± 0.004, dense 0.865 ± 0.002. **The R6 margin (2.45 points) is larger than the seed spread: 2.6 times the larger sd, with no overlap between the two ranges.** The dense-versus-boosting difference (0.14 points) is inside the spread and is not claimed. Seed 1 of the CNN was noticeably weaker (0.877), which is why three seeds were needed.

## R9: Stretch, the permutation ablation

| Model | Original pixels | Scrambled pixels (one fixed permutation) |
|---|---|---|
| Dense network | 0.874 | 0.873 |
| CNN | 0.894 | 0.868 |
| Boosted trees | 0.877 | 0.877 (unchanged: trees ignore column order) |

(Validation accuracy, mean of two seeds; the test set was not used.) Removing adjacency removes the CNN's whole advantage and nothing else, which is the most direct evidence for the explanation in R6.

## What I could not do

- **Training data:** I trained on 12,000 of the 60,000 training images, because everything ran on a 2-core CPU. With all 60,000, every model would improve, and the margin could change in either direction.
- **Boosting's tuning:** boosted trees got four settings plus early stopping, which stopped after 32 to 78 rounds. A slower learning rate with many more rounds might add a little; the flat results across the four settings suggest not much.
- **Timings:** wall-clock times are printed for the sweeps but not reported as model properties.
- **Other machines:** results on another machine may differ in the last digit, because floating-point summation order varies between CPUs and BLAS libraries.
- **Other stretches:** I did not try data augmentation or transfer learning, and no pretrained weights were used.
