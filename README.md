# Brain Tissue Segmentation: Statistics or a Neural Network?

**A network needs labelled scans, and labels are expensive. This project finds out how many it needs to beat a classical statistical method, and which of the two copes better with a different scanner.**

**Short answer:** three labelled scans were enough. With only one, it was a gamble. On a changed scanner, varying the training images helped the network much more than adding labelled scans.

![Brain slice, labels, atlas, and the brightness of each tissue](assets/cover.png)

*Real data. The histogram shows the difficulty: cortex and deep grey matter have almost the same brightness, so brightness alone cannot tell them apart.*

## The question

Measuring brain tissue (how much grey matter, white matter and fluid) is a basic step in studying ageing and dementia. Before neural networks, this was done with an elegant statistical method that is still taught and used. This project compares the two fairly:

1. **How many labelled scans does the network need** before it is better?
2. **What happens on another scanner**, where contrast, shading or noise are different?

## The two ideas

| | Statistical model | U-Net |
|---|---|---|
| **What it learns from labelled scans** | Only an atlas: how often each tissue occurs at each place | Everything: place, brightness, texture |
| **What it does with a new scan** | Works out the brightness of every tissue for *this* scan | Applies what it learned |
| **Shading of the scanner** | Estimated and removed for each scan | Must have been in the training scans |

The statistical model repeats two steps until the answer settles (expectation-maximisation):

1. Guess the tissue of every pixel from its brightness, its place in the atlas and its neighbours.
2. Use that guess to update the brightness of every tissue and the shading.

The U-Net is trained in two versions: a normal one, and one that sees a random change of contrast, shading and noise in every training step ("varied scanners"). A third method, **atlas only**, never looks at the scan. It shows how much is already known from the place alone.

![Method](assets/method.png)

## How it is judged

- **Dice** measures overlap with the reference labels, from 0 to 1. It is averaged over cortex, deep grey matter, white matter and fluid spaces.
- **All methods get the same labelled scans.** This is repeated with three different random choices.
- **The changed test scans are made by different code** than the training changes, so the network never practises on exactly the same change.

## Results

The people are split into 290 for training, 41 kept aside (not used here) and 83 for testing. All numbers below are the mean Dice on those 83 people, averaged over the three random choices of training scans.

![Overlap against the number of labelled scans, for four scanners](results/curve.png)

*The shaded area is the range over the three random choices of training scans.*

### How many labelled scans?

Test scans from the same scanner:

| Labelled scans | Atlas only | Statistical model | U-Net | U-Net, varied scanners |
|---:|---:|---:|---:|---:|
| 1 | 0.629 | 0.775 | 0.822 | **0.828** |
| 3 | 0.658 | 0.828 | **0.911** | 0.901 |
| 10 | 0.686 | 0.857 | **0.931** | 0.929 |
| 30 | 0.693 | 0.863 | 0.937 | **0.938** |
| 100 | 0.696 | 0.866 | **0.943** | 0.942 |
| 290 | 0.696 | 0.867 | **0.944** | 0.943 |

- **One scan is a gamble.** On average both networks were ahead, but it depended on which scan was labelled. For two of the three choices they beat the statistical model clearly (about 0.86 against 0.76 to 0.79). For the third they lost (0.75 and 0.76 against 0.77).
- **From three scans on, both networks won for every choice.** On the changed scanners below, this holds for the varied U-Net but not always for the normal one.
- **After 30 scans, more labels changed little.** Going from 30 to 290 scans added less than 0.01.
- **The statistical model stops improving early**, because more scans can only improve its atlas. It was weakest on fluid spaces and deep grey matter (0.83 and 0.84 with 290 scans) and best on white matter (0.94).

### What happens on another scanner?

All methods with 290 labelled scans:

| Test scans | Statistical model | U-Net | U-Net, varied scanners |
|---|---:|---:|---:|
| Same scanner | 0.867 | 0.944 | 0.943 |
| Other contrast | 0.875 | 0.894 | **0.937** |
| Coil shading | 0.867 | 0.905 | **0.941** |
| Noise | 0.843 | 0.895 | **0.925** |

- **Shading and contrast did not hurt the statistical model**, because it measures both again for every scan. Noise did.
- **The normal U-Net lost 0.04 to 0.05**, and more labelled scans did not repair that: with another contrast it scored 0.902 with 10 scans and 0.894 with 290.
- **Varying the training images did repair it**, at almost no cost on the original scanner. This network lost less than 0.02 on every changed scanner. With only 10 labelled scans it was better on all three than the normal U-Net with 290.

![One test person, on the normal scan and with coil shading](results/examples.png)

*The person for whom the statistical model scored in the middle, with 30 labelled scans. With shading, the normal U-Net loses part of the deep grey matter on the right.*

The table with every tissue is in [`results/summary.csv`](results/summary.csv). [`results/log_figures.txt`](results/log_figures.txt) has the comparison of the varied U-Net with the statistical model for every setting, with 95% intervals. Those intervals only cover the choice of test people. They do not cover the choice of training scans, which is why the number of choices won is printed next to them.

## How to run

### 1. Set up

Needs Python 3.10 or newer.

```bash
git clone https://github.com/pr0ximaCent/brain-tissue-segmentation.git
cd brain-tissue-segmentation
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first.

### 2. Check that it works

```bash
pytest                                 # made-up brains with known tissue
python -m tissue.experiment --quick    # downloads the data (25 MB), then a short run
```

### 3. Run the experiment

```bash
python -m tissue.experiment
python -m tissue.figures
```

## Files

| Path | What it does |
|---|---|
| `tissue/data.py` | Downloads the slices and splits them by person |
| `tissue/em.py` | The atlas and the statistical model |
| `tissue/network.py` | The U-Net, its training and the random scanner changes |
| `tissue/scanners.py` | The changed test scans |
| `tissue/experiment.py` | All methods, all training sizes, all scanners |
| `tissue/figures.py` | Summary table and figures |
| `tests/` | For example: a known shading must be found again |

## Ideas for changing it

- **Combine them.** Give the U-Net the statistical model's answer as a second input.
- **Better atlas.** Register the training scans to each new scan before averaging them.
- **More tissues.** The data also comes with 24 finer labels.
- **Several Gaussians per tissue** in `em.py`, because fluid is far from a single brightness.

## Limitations

- The reference labels were made by software (FreeSurfer) and not by a person. A high score means agreement with that software. The networks can learn its habits from the labels and the statistical model cannot, so part of the gap may be style and not accuracy.
- The method works on one 2D slice per person that was already aligned, with the skull removed.
- The settings of the statistical model were fixed by hand and not tuned, and it uses a single brightness per tissue. A stronger version would narrow the gap.
- Three random choices of training scans are enough to show that one scan is risky, but not to say how often it fails.
- The other "scanners" are simulated. Real differences between scanners are more complicated.

## Data

[Neurite OASIS](https://github.com/adalca/medical-datasets/blob/master/neurite-oasis.md): 414 people, one brain slice each, prepared from the OASIS-1 study. The code downloads it; the scans are not stored in this repository. Please read the [OASIS terms of use](https://sites.wustl.edu/oasisbrains/) before using the data, and cite:

- Marcus et al., *Open Access Series of Imaging Studies (OASIS)*, Journal of Cognitive Neuroscience, 2007
- Hoopes et al., *Learning the Effect of Registration Hyperparameters with HyperMorph*, MELBA, 2022

OASIS-1 was supported by grants P50 AG05681, P01 AG03991, R01 AG021910, P50 MH071616, U24 RR021382 and R01 MH56584.
