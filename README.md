# CSc 8830 Computer Vision

**Live app: https://jenifer-cv-work.streamlit.app**
**Repository: https://github.com/jwinn19464/csc8830-cv**

One Streamlit web app that runs every module assignment and the final project. Each page works
on a phone: upload buttons open the camera or photo library, and you tap on images to place points.

```
app.py                       home page            ->  streamlit run app.py
pages/                       one page per module + Fridge Oracle
cvlib/                       shared image/video I/O and phone-friendly widgets
module2/  calibrate.py  measure.py  validate.py
module3/  blur.py
module4/  segment.py  metrics.py  fourier.py
module6/  flow.py  lk.py  sfm.py
module7/  stereo.py  room.py
fridge/   keyframes.py  items.py  dates.py  quantity.py  plan.py  recipes.json
docs/     theory notes shown in each page's Theory tab
tests/    checks on synthetic data with known answers   ->  python -m pytest -q
requirements.txt  packages.txt  .streamlit/config.toml
```

## What each assignment asks for, and where it lives

| Module | Assignment | Page tabs |
|---|---|---|
| 2 | Calibrate a phone camera with a checkerboard; measure a flat object's real size from one photo taken more than 2 m away using perspective projection; validate with 20 measurements; derive how two cameras relate | Calibrate · Measure · Validate · Theory |
| 3 | Blur an image by spatial convolution and in the Fourier domain, both from scratch, and show they match (convolution theorem) | Blur two ways · Theory |
| 4 | Exact human boundary in an RGB photo (Q1) and a thermal image (Q2) with no deep learning or ML; compare with SAM2; Fourier-domain edge detection and segmentation (Q3) | RGB · Thermal · vs SAM2 · Fourier · Theory |
| 6 | Optical flow on two 30 s clips with inferences; derive Lucas-Kanade and bilinear interpolation and validate on two frames; structure from motion from 4 photos of a flat object | Optical flow · Lucas-Kanade · Structure from motion · Theory |
| 7 | Object sizes from calibrated stereo (depth first); uncalibrated stereo by hand; room dimensions from stereo video | Stereo rig · Measure objects · Room size · Theory |
| Project | Fridge Oracle: a fridge/pantry sweep becomes a dated inventory and a cooking plan, reusing the modules | Scan · Inventory · What to cook · How it works |

Done outside the app: the SAM2 masks (GPU Colab, snippet at the top of `module4/metrics.py`) and the
handwritten Module 7 uncalibrated-stereo derivation.

## Run it on your computer

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                    # 11 tests should pass
streamlit run app.py
```

Date reading in Fridge Oracle needs Tesseract (`brew install tesseract`, or `sudo apt install tesseract-ocr`).
Without it, you type the dates in the Inventory tab.

## The live app

The app is live at **https://jenifer-cv-work.streamlit.app** and deploys straight from this
repository: pushing to `main` redeploys it within a minute or two. Add it to your phone's home
screen from the Share menu so it opens like an app rather than a browser tab.

To deploy a fresh copy: share.streamlit.io → sign in with GitHub → **Create app → Deploy a public
app from GitHub** → this repository, branch `main`, main file `app.py`. The first build installs
`requirements.txt` and Tesseract from `packages.txt` and takes a few minutes.

Apps on the free tier go to sleep after several days without visitors. The first visit after that
shows a "wake up" button and takes about a minute.

