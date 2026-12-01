# DISB private Kaggle handoff

The outer ZIP includes the notebook, full training and evaluation inputs, the frozen Rossmann SeqFT Day‑0 checkpoint, and separate Paper 1 and Paper 2 source folders. The input files are base64-encoded to preserve the original archive bytes through Kaggle upload. The notebook verifies their SHA‑256 values before training.

## 1. Upload the inputs

1. Unzip the handoff on your computer.
2. On Kaggle, open **Datasets → New Dataset**. Select the local upload option, upload the **three files inside `kaggle_input/`** together, and keep the dataset **Private**. A suggested title is `DISB dual T4 seed 0 inputs`. Select **Create** and wait for processing.
3. If the person running the notebook uses a different account, add them under the dataset’s **Settings → Sharing** with viewing access. Notebook sharing and dataset sharing are separate. [Kaggle dataset instructions](https://www.kaggle.com/docs/datasets)

```text
kaggle_input/
  paper1-b300-tabpc-scaled-authorized-inputs.tar.gz.b64
  disb_seed0_cycle_inputs.zip.b64
  disb_rossmann_news_seed0_inputs.zip.b64
```

Upload those three files individually in the same Kaggle Dataset. Keep their names. The outer handoff ZIP stays on your computer.

## 2. Import and verify the notebook

1. Create a private Kaggle notebook. In its editor, use **File → Import Notebook** and select `DISB_Paper1_Paper2_Dual_T4_Seed0.ipynb` from the extracted handoff.
2. In the **Input** panel, choose **Add Input**, find your new private dataset by title, and attach it. The notebook finds the files under `/kaggle/input` regardless of your dataset slug.
3. Keep `LAUNCH_TRAINING = False` in the first code cell, choose dataset selectors using the table below, and run all cells. Look for **Verified the sealed Paper 1 workspace**, **Verified both input archives**, and the selected job list. This verification needs no GPU. [Kaggle notebook instructions](https://www.kaggle.com/docs/notebooks)

## 3. Choose exactly what to run

Edit these variables in the first code cell. The notebook assigns one GPU to each paper. A dataset selection runs all the published variants for that dataset.

| What to run | `PAPER1_DATASETS` | `PAPER2_DATASETS` |
|---|---|---|
| Full Paper 1 and Paper 2 queues | `None` | `None` |
| News and Rossmann together | `["news"]` | `["rossmann_w61"]` |
| One Paper 1 dataset | `["diabetes"]` (or any Paper 1 key below) | `[]` |
| One Paper 2 dataset | `[]` | `["airbnb"]` (or any Paper 2 key below) |
| Several datasets on each paper | `["news", "beijing"]` | `["rossmann_w61", "metro_w24"]` |

`None` means the full queue and `[]` leaves that paper's lane idle. Selected datasets still run in the table order. Both selectors together must include at least one dataset to launch.

| Paper | Dataset | Exact selector key | Fits |
|---|---|---|---:|
| 1 | News | `news` | 2 |
| 1 | Diabetes | `diabetes` | 2 |
| 1 | Beijing | `beijing` | 2 |
| 1 | Adult | `adult` | 2 |
| 1 | Default | `default` | 2 |
| 1 | Magic | `magic` | 2 |
| 1 | Shoppers | `shoppers` | 2 |
| 2 | Rossmann | `rossmann_w61` | 3 |
| 2 | Airbnb | `airbnb` | 4 |
| 2 | Metro | `metro_w24` | 4 |
| 2 | Energy | `energy_w24` | 4 |
| 2 | ETTh1 | `etth1_w24` | 4 |
| 2 | Bike | `bike_w7` | 4 |

**Paper 1 has 14 fits.** Each of the seven datasets runs historical normalized endpoint reference recoupling and `exact_step_matched`, with seed 0, the same data and model configuration, and 50,000 main updates per arm. Each fit writes its own checkpoint and decoded evidence under a separate recoupling-law folder.

**Paper 2 has 23 fits.** For the full queues, the first GPU starts with News and the second with Rossmann. Remaining priority follows canonical TRAIN row count. Every fit uses seed **0**, ten cycles, and **50,000 main updates**. Each portable Paper 2 dataset runs WindowAxial and SeqFT under both historical recoupling and `exact_step_matched`. Rossmann runs both unconditional WindowAxial laws plus one calendar-conditioned SeqFT lag‑7 fit with the frozen Day‑0 initializer. Fresh portable SeqFT retains the separate historical 20,000-update Day‑0 stage.

## 4. Launch and retain results

1. Under notebook **Settings**, select **Accelerator → GPU T4 x2** and confirm the dataset is still attached.
2. If the current Kaggle image lacks the pinned Paper 1 packages, enable **Internet** in notebook settings and set `ALLOW_PIP_INTERNET = True`. The notebook then installs the missing training stack into a separate environment. An authorized offline wheel dataset can instead be attached and set as `WHEELHOUSE`; the wheelhouse must match the Kaggle Python and Linux architecture. This package-install step applies when Paper 1 is selected.
3. Set `LAUNCH_TRAINING = True` and confirm your selectors. Use **Save Version → Save & Run All** to run a saved version with retained outputs, or run the cells interactively and save the working output folder before ending the session. [Kaggle notebook instructions](https://www.kaggle.com/docs/notebooks)
4. Track both lanes in the notebook log. Each fit writes its own status, logs, checkpoints, and decoded readout receipts under `/kaggle/working/disb_dual_t4_seed0/`. `QUEUE_STATUS.json` summarizes the run and `SESSION_SELECTION.json` records the selected indices. Paper 1 runs decoded marginal diagnostics inline. Its full benchmark uses the separate evaluator instructions in [paper1/README.md](paper1/README.md).
5. To continue in a later session, attach the prior private notebook output or a private dataset containing the **whole** saved `disb_dual_t4_seed0/` folder. Set `RESUME_FROM` to that folder’s path under `/kaggle/input`, where `QUEUE_PLAN.json`, `paper1/`, and `paper2/` are siblings. Keep the same matched-arm notebook for resume. The earlier single-arm handoff used a different queue identity. You can change selectors within this matched-arm notebook. Complete fits are verified and skipped, and incomplete fits use the saved continuation state. A selected group may take more than one session.

Both readouts stay separate. Cycle 10 is terminal, and earlier cycles record convergence. The full Paper 2 queue includes both recoupling laws and schedules about 1.93× the updates of the single-law version, including Day‑0. Actual T4 runtime is unmeasured.

[Paper 1](paper1/README.md) · [Paper 2](paper2/README.md) · [Paper 1 queue](paper1/QUEUE.tsv) · [Paper 2 queue](paper2/QUEUE.tsv)
