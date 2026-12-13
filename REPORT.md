# Neural Style Transfer

## Repainting a Photo in the Style of a Painter

**Programming for AI — Group Project**
COMSATS University Islamabad

**Member 1:** _[Name — to be added]_ — _[Registration No. — to be added]_

**Member 2:** _[Name — to be added]_ — _[Registration No. — to be added]_

**Instructor:** _[Instructor name]_

**Date:** _[Submission date]_

---

## Abstract

This project turns an ordinary photo into a new artwork in the style
of a painter. We use a pretrained VGG19 neural network from
TensorFlow/Keras (frozen, not trained by us). The network measures the
photo's **content** (what is in the scene) and the painting's
**style** (colours and textures, using Gram matrices). Then gradient
descent slowly changes the pixels of a copy of the photo until it
matches both. The project is one main Python file
(`style_transfer.py`) plus a small Streamlit interface, and it is
built directly from our Programming for AI lab manuals (Labs 01–04
and Lab 10). Sample result: Faisal Mosque, Islamabad, repainted in
Van Gogh's style.

## 1. Introduction

**Problem:** Build a network that learns the style of a painter or art
movement and turns ordinary photos into new artworks in that style.

A normal photo filter only changes colours. Artistic style is more
than colour: it includes brush strokes, texture and colour patterns
at different sizes. Neural style transfer (Gatys et al., 2016) solves
this by separating **content** and **style** inside a convolutional
neural network, then recombining them. This is a computer-vision
application (Lab 01: machines interpreting and generating visual data).

**Objectives:** (1) implement style transfer with TensorFlow/Keras as
taught in Lab 10; (2) use OpenCV image processing from Labs 02–04;
(3) keep the code simple enough for both members to explain;
(4) provide preset paintings and a simple interface.

## 2. Lab manuals used

| Lab | Topic | Use in this project |
|---|---|---|
| Lab 01 | Introduction to Computer Vision | Project motivation and applications. |
| Lab 02 | Image Filtering (OpenCV, Gaussian blur, Sobel) | Loading images with OpenCV; Gaussian blur smoothing in the edge map. |
| Lab 03 | Edge Detection (Sobel gradients) | Sobel edge map of the photo showing the structure the content loss preserves (`output/content-edges.jpg`). |
| Lab 04 | Image Transformations (scaling/resizing) | Resizing photo and painting to a common size before processing. |
| Lab 10 (file named Lab_09) | Neural Networks in TensorFlow/Keras: activations, gradient descent, SGD | Core: pretrained VGG19 (ReLU activations) from `tf.keras.applications`, frozen; Gram-matrix style loss; gradient descent (`tf.GradientTape`, Adam/SGD) optimising the output image. |
| Lab Assignment 1 | Edge Detection applications | Background for the Lab 03 edge map. |
| Lab 05 | Stereo/Epipolar Geometry | Not used — depth from two cameras, not relevant here. |
| Lab_10 file | NLP and LLMs | Not used — language models, not images. |
| Labs 06, 07, 08 | — | Not provided to us; nothing claimed from them. |

## 3. Method

**Step 1 — Prepare images (Labs 02, 04).** Load photo and painting
with OpenCV, convert BGR→RGB, resize to 256 px keeping aspect ratio,
and resize the painting to the photo's size.

**Step 2 — Extract features (Lab 10).** Load VGG19 pretrained on
ImageNet and freeze it (`trainable = False`). Read activations from
`block5_conv2` for content and `block1_conv1` … `block5_conv1` for
style. Early layers see edges/textures; deep layers see objects.

**Step 3 — Losses.**

- Content loss = mean squared difference between deep features of the
  output and the photo. This keeps the scene layout.
- Style loss = mean squared difference between **Gram matrices** of
  the output and the painting. A Gram matrix records which features
  occur together (colour/texture), ignoring position — that is style.
- Total variation loss keeps the result smooth.

Total loss = 10⁴ × content loss + 10⁻² × style loss + 30 × TV loss
(standard values from the TensorFlow tutorial).

**Step 4 — Gradient descent (Lab 10).** Start from a copy of the
photo. For a few hundred steps (300 by default), `tf.GradientTape` computes gradients of the
loss with respect to the **image pixels**, and the optimizer (Adam,
or SGD with `--optimizer sgd`) updates the pixels. Pixels are clipped
to [0, 1] after each step. The network weights never change.

## 4. Implementation

One main file, `style_transfer.py` (about 260 lines, commented):
`load_image`, `resize_to`, `make_edge_map` (Labs 02–04);
`build_feature_extractor`, `gram_matrix`, `compute_loss`,
`run_style_transfer` (Lab 10); saving result + comparison image.
`app.py` is a small Streamlit page: upload photo, choose preset
painting (Van Gogh / Hokusai / Monet, public domain from Wikimedia
Commons), set size/steps/style strength, download result.

Run: `pip install -r requirements.txt`, then
`python style_transfer.py` or `streamlit run app.py`.

## 5. Results

We ran the project on CPU with TensorFlow 2.22 (CPU build):
Faisal Mosque photo (content) + Van Gogh, *Starry Night Over the
Rhône* (style), image size 256×192, 600 gradient-descent steps,
Adam optimizer, default weights.

![Content photo, style painting and result](output/comparison.jpg)

*Figure 1 — Content | Style | Result. The mosque's minarets and roof
shape are preserved, while the sky becomes dark blue with yellow
star-like highlights and visible brush-stroke texture from the painting.*

Total loss decreased from about 177.6 million at step 1 to about
5.38 million at step 600 (about 97% lower), showing that gradient
descent is working: the output moves closer to the painting's style
while the content loss keeps the scene recognisable. On this shared
CPU the 600-step run took roughly 10 minutes including TensorFlow
start-up; 200–300 steps already show a clear effect in a few minutes,
and a free Colab GPU is much faster. More steps and larger size
(512 px on GPU) give a cleaner, stronger painting effect.

The Sobel edge map below (Labs 02–03) shows the photo structure —
minaret and roof outlines — that the content loss preserves:

![Sobel edge map of the content photo](output/content-edges.jpg)

*Figure 2 — Edge map of the content photo (Gaussian blur + Sobel).*

The other two presets (Hokusai, Monet) run with the same command,
for example:
`python style_transfer.py --style images/style-hokusai.jpg`


## 6. Team division (50/50)

- **Member 1 — neural network part:** VGG19 extractor, Gram matrix,
  losses, gradient-descent loop; weights/steps experiments; method
  and results sections.
- **Member 2 — image processing and interface:** OpenCV loading,
  resizing, Sobel edge map, Streamlit app, preset paintings, testing
  with different photos; introduction and lab-mapping sections.
- Both members can run and explain the complete flow for the viva.

## 7. Limitations and future work

Slow on CPU (minutes per image at 256 px; seconds on a GPU/Colab).
Very high style weight can distort the scene. One painting style at
a time. Future work: faster feed-forward style transfer, video,
mixing two painters, protecting faces with a mask.

## 8. Conclusion

Using only our lab-manual concepts — OpenCV filtering/edges/resizing
(Labs 02–04) and TensorFlow/Keras neural networks with gradient
descent (Lab 10) — we built a working system that repaints a photo in
a painter's style. The key idea: freeze the network, and let gradient
descent optimise the image until it matches the photo's content and
the painting's style.

## References

1. Gatys, Ecker & Bethge (2016), *Image Style Transfer Using
   Convolutional Neural Networks*, CVPR.
2. TensorFlow, *Neural style transfer* tutorial.
   https://www.tensorflow.org/tutorials/generative/style_transfer
3. Simonyan & Zisserman (2015), *Very Deep Convolutional Networks*
   (VGG19), ICLR.
4. Wikimedia Commons, preset painting source pages (see README).
