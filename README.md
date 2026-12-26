# Human Activity and Posture Recognition Using Machine Learning

CSE 466.1 project, Department of Computer Science and Engineering, East Delta University.
Team: Boyshaki Dutta Nisha and Tonmoy Bhowmik.

The app recognises 12 activities and postural transitions from smartphone accelerometer
and gyroscope data.

- **CSV prediction:** upload rows of 561 features, or a recording exported from the live tab.
- **Live Sensor Test:** reads the phone's sensors in Chrome and predicts about every 1.3 s.

Classes: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING,
STAND_TO_SIT, SIT_TO_STAND, SIT_TO_LIE, LIE_TO_SIT, STAND_TO_LIE, LIE_TO_STAND.

## Clean install

Needs Git and 64-bit Python 3.12 or 3.14. The dataset is **not** needed to run the app.

Windows (Command Prompt):

```
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS or Linux: use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

To check the install, open the printed address, tick **Use the sample file**, and confirm that
a predictions table and a confusion matrix appear.

## Using the live tab

Browsers give sensor access only to `https://` pages (or `localhost`). Use the deployed
`https://...streamlit.app` address on the phone. Tested phone: Xiaomi Redmi Note 14 Pro+,
Google Chrome on Android.

1. Turn the phone sideways, right-hand edge of the screen up.
2. Fix it firmly at the front of the waist, screen facing away from the body.
3. Press **Start**. A prediction appears after about 6 seconds.
4. Optional: press **Calibrate standing**, then stand straight and still for 7 seconds.
   This corrects a phone that leans on the waist. Repeat it after every Start.

Keep the screen on. **Stop** ends the recording and **Export CSV** saves it.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
3. Select the repository, branch `main`, main file `app.py`.
4. Under **Advanced settings**, choose Python 3.12.
5. Press **Deploy**.

Dependencies come from `requirements.txt` and settings from `.streamlit/config.toml`.
No secrets are needed.

## Models and results

Two models are used because the dataset's published 561 features could not be rebuilt
reliably from raw phone readings.

| | CSV model | Live model |
|---|---|---|
| File | `models/final_model.joblib` | `models/live_model.joblib` |
| Input | 561 published features + 9 summary features | 160 features from raw signals |
| Algorithm | RBF SVM (C=10), calibrated | Logistic regression (C=0.1), calibrated |
| Cross-validation Macro F1 | 0.851 | 0.865 |
| Test Macro F1 | 0.866 | 0.847 |
| Test accuracy | 0.942 | 0.901 |

Cross-validation is 5-fold, grouped by subject, on the 21 training subjects, and probability
calibration is grouped by subject too. The 9 test subjects are never used for training or
model selection. Their scores had been looked at during earlier development.

## Reproducing the results

1. Download "Smartphone-Based Recognition of Human Activities and Postural Transitions" from
   https://archive.ics.uci.edu/dataset/341
2. Extract it into a folder inside `data/`, so that it contains `Train/`, `Test/`,
   `RawData/` and `features.txt`.
3. Run, in this order:

```
python src/data_inspection.py
python src/cv_feasibility.py
python src/feature_engineering.py
python src/feature_comparison.py
python src/model_comparison.py
python src/train_final_model.py
python src/train_live_model.py
```

Use the Python inside `.venv`. The last two scripts overwrite the saved models and their
reports. Random seeds are fixed at 42. The comparison scripts are exploratory and use 3 folds;
the reported results come from the last two scripts.

## Project layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit app and CSV prediction |
| `src/sensor_test.py` | Browser sensor capture and live display |
| `src/live_predict.py` | Live and recording predictions, standing calibration |
| `src/live_features.py` | Signal processing shared by training and live use |
| `src/train_final_model.py`, `src/train_live_model.py` | Training |
| `models/` | Saved models, labels, feature names, sample input |
| `reports/` | Cross-validation and test results |

## Limitations

- Trained on one phone position (waist) and 30 volunteers. Other positions give wrong results.
- Sitting and standing look alike to a waist sensor and are sometimes confused.
- Transitions are short and rare, and less reliable than the other classes.
- There is no "unknown" class: any movement is assigned to one of the 12.
- Accuracy with real phone use has not been measured. The test scores come from the dataset.
- Not for medical or safety use.

## Data and acknowledgements

The dataset is not included. Its terms require this citation and prohibit commercial use:

> J.-L. Reyes-Ortiz, L. Oneto, A. Sama, X. Parra, D. Anguita. Transition-Aware Human Activity
> Recognition Using Smartphones. Neurocomputing, Springer, 2015.

Parts of the code and documentation were written with AI assistance (Claude).
