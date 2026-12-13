# Neural Style Transfer

**Programming for AI — Group Project (2 members)**
COMSATS University Islamabad

| Member | Name | Registration No. |
|---|---|---|
| 1 | _[Name — to be added]_ | _[Reg. No. — to be added]_ |
| 2 | _[Name — to be added]_ | _[Reg. No. — to be added]_ |

## What this project does

It takes an ordinary **photo** and a **painting**, and creates a new
artwork: the photo's scene (buildings, layout) stays the same, but the
colours and brush-stroke texture come from the painting.

Example included in this project: a photo of **Faisal Mosque,
Islamabad** repainted in the style of **Van Gogh** (also Hokusai and
Monet presets are included). See `output/comparison.jpg`.

## How it works (simple explanation)

1. We load a ready-made neural network, **VGG19**, from
   TensorFlow/Keras. It was already trained on millions of images
   (ImageNet), so we **freeze** it — we never change its weights.
2. VGG19 looks at the photo: its deep layers describe **what** is in
   the photo (content). It looks at the painting: its layers describe
   the **colours and textures** (style), measured with a mathematical
   tool called a **Gram matrix**.
3. We start with a copy of the photo and use **gradient descent**
   (Lab 10) to change its pixels little by little, until the image
   matches the photo's content **and** the painting's style at the
   same time.

So in this project gradient descent optimises the **image**, not the
network weights. That is the main idea to explain in the viva.

## Lab manuals used

This project is built from our Programming for AI lab manuals:

| Lab | Topic | Where it is used in this project |
|---|---|---|
| **Lab 01** | Introduction to Computer Vision | Project idea and applications: turning photos into artworks is a computer-vision task (image understanding + generation). |
| **Lab 02** | Image Filtering (OpenCV, NumPy, Gaussian blur, Sobel) | `load_image()` loads images with OpenCV (`cv2.imread`); `make_edge_map()` uses Gaussian blur smoothing before edge detection. |
| **Lab 03** | Edge Detection (Sobel gradients, Canny) | `make_edge_map()` computes Sobel X/Y gradients and edge magnitude of the photo — the structure (minarets, roof lines) that the content loss must preserve. Saved as `output/content-edges.jpg`. The gradient idea also connects to gradient descent in Lab 10. |
| **Lab 04** | Image Transformations and Warping (scaling/resizing) | `load_image()` resizes the photo keeping aspect ratio; `resize_to()` scales the painting to the photo's size so both can be processed together. |
| **Lab 10** (file named `Lab_09`) | Neural Networks in TensorFlow/Keras: activation functions, gradient descent, SGD | **Core of the project.** VGG19 is loaded with `tf.keras.applications` (its layers use ReLU activations); losses are computed from its activations; `tf.GradientTape` + an optimizer (Adam by default, SGD selectable) performs gradient descent on the output image, like Lab 10 Activities 4–6 and 10. |
| Lab Assignment 1 | Edge Detection applications | Background for Lab 03 use above (edge detection on real scenes). |
| Lab 05 | Stereo and Epipolar Geometry | **Not used** — it is about depth from two cameras, not relevant to style transfer. |
| Lab_10 file | Understanding NLP and LLMs (Hugging Face link) | **Not used** — it is about language models, not images. |
| Labs 06, 07, 08 | — | **Not provided** to us, so nothing from them is used or claimed. |

## How to run

Python 3.10+ needed. Free tools only.

```bash
pip install -r requirements.txt

# Main script (default: Faisal Mosque photo + Van Gogh style)
python style_transfer.py

# Your own photo and painting
python style_transfer.py --content my-photo.jpg --style images/style-hokusai.jpg \
    --output output/result.jpg --size 256 --steps 300

# Simple web interface
streamlit run app.py
```

Notes:

- First run downloads the pretrained VGG19 weights (about 80 MB for
  the part we use) — internet needed once.
- On a normal CPU laptop, `--size 256 --steps 300` takes a few
  minutes. On free Google Colab (GPU) it takes under a minute and you
  can use `--size 512`.
- `--style-weight` higher = more painting, less photo.
  `--optimizer sgd` uses the SGD optimizer from Lab 10 instead of Adam.

## Files

```
style_transfer.py     <- the whole project logic, one file, commented
app.py                <- small Streamlit interface (optional)
images/               <- sample photo + 3 preset paintings
output/               <- result.jpg, comparison.jpg, content-edges.jpg
REPORT.md / REPORT.pdf <- short project report
requirements.txt
```

## Team division (50 / 50)

**Member 1 — Neural network part (Lab 10 core)**
`build_feature_extractor()`, `gram_matrix()`, `compute_loss()`,
`run_style_transfer()` in `style_transfer.py`; choosing style/content
weights and steps; report sections: method and results.
Must explain: frozen VGG19, Gram matrix, content vs style loss,
gradient descent on the image.

**Member 2 — Image processing + interface part (Labs 01–04)**
`load_image()`, `resize_to()`, `make_edge_map()`, saving/comparison
images, `app.py` Streamlit interface, preset paintings and testing
with different photos; report sections: introduction, lab-manual
mapping, limitations.
Must explain: OpenCV loading/resizing, Gaussian blur + Sobel edge map,
how the app works, where the preset paintings come from.

**Both members** must be able to run the project and explain the full
flow (photo + painting → VGG19 features → losses → gradient descent →
result), because viva questions are not divided by part.

## Preset paintings (public domain)

Downloaded from Wikimedia Commons, downscaled copies in `images/`:

- Van Gogh, *Starry Night Over the Rhône* (1888) — public domain.
  https://commons.wikimedia.org/wiki/File:Vincent_van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg
- Hokusai, *The Great Wave off Kanagawa* (c. 1831) — public domain.
  https://commons.wikimedia.org/wiki/File:Tsunami_by_hokusai_19th_century.jpg
- Monet, *Water Lilies* (1916) — public domain.
  https://commons.wikimedia.org/wiki/File:Monet_Water_Lilies_1916.jpg
- Sample photo: Shah Faisal Masjid, Islamabad, by Fraz.khalid1 — CC0.
  https://commons.wikimedia.org/wiki/File:Shah_Faisal_Masjid,_Islamabad.JPG

## References

1. Gatys, Ecker & Bethge (2016), *Image Style Transfer Using
   Convolutional Neural Networks*, CVPR.
2. TensorFlow tutorial, *Neural style transfer*.
   https://www.tensorflow.org/tutorials/generative/style_transfer
3. Simonyan & Zisserman (2015), *Very Deep Convolutional Networks for
   Large-Scale Image Recognition* (VGG19), ICLR.
