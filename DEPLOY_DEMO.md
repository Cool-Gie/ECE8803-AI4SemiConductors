# Deploying the demo (app.py)

The demo has not been deployed. This file lists the steps for whoever deploys it. Every step that needs an account or
a token is done by that person.

## Run it locally first

From the repo root:

```
pip install -r requirements.txt
python test_app.py      # about 45 s; should end with "5 passed, 0 failed"
python app.py           # open http://127.0.0.1:7860
```

At startup the app fits the baseline, rule limits, classifier and Kalman limits once, on the notebook's own seeds
(about 20 s on a laptop; slower on a small cloud CPU). After that each click takes well under a second.

## Option A: Hugging Face Spaces (permanent link)

1. Sign in at huggingface.co and create a new Space ("New Space"). Choose the **Gradio** SDK and the free CPU hardware.
   Public or private is your choice.
2. Upload these files from the repo root, keeping the folder names:

   | file or folder | why the app needs it |
   |---|---|
   | `app.py` | the demo |
   | `DriftDiagnosis.ipynb` | the app loads the methods from this notebook |
   | `DataSimulator.ipynb` | the notebook loads Chris K.'s simulator from here |
   | `synthetic_output/` (at least `healthy.csv`) | the notebook checks that the simulator still reproduces this file |
   | `results/manifest.json` | the Kalman q values and tuned rule settings the notebook chose |
   | `requirements.txt` | Python packages (Spaces installs them) |

   Not needed on the Space: the other notebooks, `results/*.csv`, `gauge_output/`, `data/`, `test_app.py`.
3. The Space's own `README.md` (the one Hugging Face creates in the Space, not this repo's README) starts with a settings
   block. Set it to:

   ```
   ---
   title: Process drift or metrology drift?
   sdk: gradio
   sdk_version: 6.33.0
   app_file: app.py
   python_version: "3.13"
   ---
   ```

   `sdk_version` is the Gradio version the app was tested with. Python 3.13 is the version that produced the saved results.
   If the Space offers other package versions than the tested ones (see `requirements.txt`), the classifier fit can change
   slightly; run `python test_app.py` with the same versions to check.
4. Optional, for a faster build: in the Space's copy of `requirements.txt`, drop `seaborn` and `jupyter` (the app does
   not use them).
5. Wait for the build to finish, open the Space and click "Simulate and diagnose" for a few scenarios.

Alternatively, `gradio deploy` run from a folder holding only the files above uploads them and creates the Space; it asks
for a Hugging Face write token, so the account owner runs it.

## Option B: a temporary public link from your own computer

```
python app.py --share
```

This calls `demo.launch(share=True)`. Gradio prints a public `https://....gradio.live` link that forwards to the app
running on your computer. The link works only while your computer and the app keep running, and it expires after
one week. Anyone with the link can use the demo, so share it only with the people who should see it.
