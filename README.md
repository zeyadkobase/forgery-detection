# Local ID and document screening

Double-click Start.cmd and visit http://127.0.0.1:8765. Stop the foreground server with Ctrl+C. This app is for research. No screening result certifies authenticity. It listens on loopback, accepts JPEG and PNG up to 20 MB and 16 megapixels per file, and processes uploads in memory. Refresh the browser to clear the visible session.

## Select the appropriate check

* ID card uses fantasy.xml. Supply a full, tightly cropped ID. Training uses fictional cards. Real government IDs, screenshots, scans from other devices and unseen edits can behave differently.
* Compare with trusted copy works for IDs and documents. Select the suspect upload first and a known original of the same page second. The app aligns local features with a homography, blurs small pixel variations, and marks significant intensity differences. Red outlines may also reflect shadows, capture angle and alignment. Matching copies may both be fake. Tiny changes, color-only edits and changes outside the overlap can be missed.
* General image uses casia.xml. It evaluates whole photographs for editing signals. It does not check document content or identity.
* Document regions requires authorized DocTamper training data. The optional model scores overlapping windows and returns the maximum. Region results do not measure full-page specificity.
* Research demo retains the original ELA CNN with Grad-CAM or a 16-window scan. The Original and Edited buttons load synthetic invoice examples and switch to this mode. The demo checkpoint is trained on 180 synthetic invoice pairs. Use this mode for demonstration only.

## Local training

The local models are separate OpenCV random forests with 160 trees and 238 features describing JPEG recompression, high-frequency residuals and block boundaries. Each score is the fraction of votes for the edited class. Review thresholds maximize balanced accuracy on validation data. See the JSON file beside each XML model for class counts and held-out metrics. The displayed ELA image is a compression visualization. It is not a predicted edit mask.

Use Python 3.12. On a fresh installation run the following from PowerShell.

    python -m pip install --target .deps numpy pillow opencv-python-headless==4.11.0.86 lmdb
    python download_data.py
    python train_local.py fantasy casia

The downloader uses curl and temporary parts inside datasets. Successful checks remove only generated download parts. The two archives total about 5.3 GB. Sources are https://zenodo.org/records/17063366 and https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset . Respect the original usage terms. CASIA uses filename-hashed image splits, so related images can cross partitions. FantasyID reserves the publisher test set. Training balances classes by downsampling. The software loads XML models on demand.

## Adding DocTamper

Follow the academic access process at https://github.com/qcf-568/DocTamper . Do not share passwords. After approval, place extracted LMDB folders inside datasets/DocTamper. Keep the training folder name containing Train and hold out the remaining evaluation folders. Install lmdb in .deps if needed. Run python train_local.py documents and refresh. sources.py reads up to 5,000 pages per folder and samples one mask-positive and one nonblank mask-free crop where possible. These pairs stay together. They do not supply authentic document pages. A mock database only verifies the reader.

## Colab training

Train_ID_Documents.ipynb is a separate VGG16 and ResNet50 fusion experiment. Follow the first cell to stage the archives in Google Drive. It uses JPEG quality 90, 224 by 224 ELA, frozen ImageNet backbones, global average pooling, concatenation and a binary head. Results are reported separately for each domain. Train_Fusion.ipynb remains the original CASIA-only notebook. Neither notebook has been run here. Versions and dataset splits can affect performance.

To use your own trusted Colab checkpoint in Research mode, stop the server, run the following and place fusion.keras beside server.py. Match your Colab TensorFlow version when possible.

    python -m venv .fusion
    .\.fusion\Scripts\python.exe -m pip install tensorflow pillow opencv-python-headless

Run Start.cmd. Remove the checkpoint from this directory to return to the synthetic CNN.

## Checks

Run python test_app.py for the original behavior. Install optional test packages with python -m pip install --target .reader lmdb playwright and run python test_screening.py and python check_ui.py with Edge installed. The latter uses a temporary browser profile.

POST /api/v1/analyze accepts multipart file and mode. The frontend uses /api/detect with image instead of file. Modes include fantasy, casia, documents, compare (add reference), image and document. Comparison returns boxes in preview x, y, width, height coordinates and a null score.

## Local benchmark results

FantasyID is research only. Its validation recall was 96.7%, but on the publisher test split it detected only 312 of 1,085 attacks and flagged 151 of 300 originals. ROC AUC was 0.363. The app shows INCONCLUSIVE for every FantasyID vote. The public archive contains 3,284 labeled images plus examples. We held out training filenames by hash for validation and trained on a balanced subset. The test set includes new attacks and some card identities overlap with training. Do not infer government ID validity.

CASIA v2 correctly classified 2,213 of 2,516 test photos. It flagged 970 of 1,014 edits and 259 of 1,502 originals. ROC AUC was 0.944. The split differs from the thesis. The results are local research measurements only.
