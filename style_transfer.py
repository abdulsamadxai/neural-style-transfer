"""
Neural Style Transfer - Programming for AI group project (2 members)

Idea: take an ordinary photo (content) and a painting (style), and make a
new image that keeps the photo's scene but looks painted in that style.

How it works, in simple words:
  1. A ready-made neural network (VGG19, from TensorFlow/Keras) looks at
     both images. We do NOT train VGG19 - its weights stay frozen.
  2. Deep layers of VGG19 tell us WHAT is in the photo (content).
     Early-to-deep layers tell us the painting's colours/textures (style),
     measured with a Gram matrix.
  3. We start with a copy of the photo and use gradient descent
     (Lab 10) to slowly change its pixels until content loss + style
     loss become small. So gradient descent optimises the IMAGE here,
     not the network weights.

Lab manuals used (see README for the full table):
  Lab 01 Computer Vision      - why this project / applications
  Lab 02 Image Filtering      - OpenCV loading, Gaussian blur, Sobel
  Lab 03 Edge Detection       - Sobel edge map of the photo (structure)
  Lab 04 Transformations      - resizing images to a common size
  Lab 10 Neural Networks      - TensorFlow/Keras, activations (ReLU in
    (file named Lab_09)         VGG19), gradient descent / SGD / Adam
  Lab 05 and Lab_10 (NLP)     - not used (not relevant to this project)
  Labs 06, 07, 08             - were not provided to us

Run:
  python style_transfer.py --content images/content-faisal-mosque.jpg \
      --style images/style-van-gogh.jpg --output output/result.jpg
"""

import argparse
import os

# Streamlit Cloud fix: oneDNN/threading caused a native crash there when
# VGG19 loaded, so set these BEFORE TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

# Layers of VGG19 we read features from (standard choice, as in the
# official TensorFlow neural style transfer tutorial).
CONTENT_LAYER = "block5_conv2"
STYLE_LAYERS = ["block1_conv1", "block2_conv1", "block3_conv1",
                "block4_conv1", "block5_conv1"]


# ----------------------------------------------------------------------
# Step 1: load and prepare images  (Lab 02, Lab 03, Lab 04)
# ----------------------------------------------------------------------
def load_image(path, size=256):
    """Load an image with OpenCV and resize it (Lab 02 + Lab 04).

    The longest side becomes `size` pixels; aspect ratio is kept
    (scaling transformation, Lab 04). Returns a float array 0..1.
    """
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)          # OpenCV loads BGR
    h, w = image.shape[:2]
    scale = size / max(h, w)
    image = cv2.resize(image, (round(w * scale), round(h * scale)))
    return image.astype(np.float32) / 255.0


def resize_to(image, shape):
    """Resize `image` to the (height, width) of another image (Lab 04),
    so the style painting matches the photo size before processing."""
    return cv2.resize(image, (shape[1], shape[0]))


def make_edge_map(image):
    """Sobel edge map of the photo (Lab 02 smoothing + Lab 03 edges).

    This shows the structure (minarets, roof lines) that the content
    loss must preserve. Saved next to the result for the report/demo.
    """
    gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)               # Lab 02
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)   # Lab 03
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)


# ----------------------------------------------------------------------
# Step 2: the neural network - pretrained VGG19, frozen  (Lab 10)
# ----------------------------------------------------------------------
_EXTRACTOR = None


def build_feature_extractor():
    """VGG19 from tf.keras.applications, used only to extract features.

    VGG19 is a CNN whose layers use ReLU activations (Lab 10, Activity 2).
    It was already trained on ImageNet, so we freeze it
    (trainable = False) and only read activations from chosen layers.
    """
    global _EXTRACTOR
    if _EXTRACTOR is not None:
        return _EXTRACTOR
    vgg = tf.keras.applications.VGG19(include_top=False, weights="imagenet")
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in STYLE_LAYERS]
    outputs.append(vgg.get_layer(CONTENT_LAYER).output)
    _EXTRACTOR = tf.keras.Model(vgg.input, outputs)
    return _EXTRACTOR


def get_features(extractor, image):
    """Run one image (0..1) through VGG19; return (style feats, content feat)."""
    batch = tf.expand_dims(image * 255.0, axis=0)
    batch = tf.keras.applications.vgg19.preprocess_input(batch)
    outputs = extractor(batch)
    return outputs[:-1], outputs[-1]


def gram_matrix(feature_map):
    """Gram matrix: which features occur together (colour/texture style).

    feature_map shape: (1, height, width, channels).
    Result shape: (1, channels, channels). Position is ignored, which is
    exactly why it captures style and not the scene layout.
    """
    result = tf.linalg.einsum("bijc,bijd->bcd", feature_map, feature_map)
    height, width = feature_map.shape[1], feature_map.shape[2]
    return result / tf.cast(height * width, tf.float32)


# ----------------------------------------------------------------------
# Step 3: losses + gradient descent on the image  (Lab 10)
# ----------------------------------------------------------------------
def compute_loss(extractor, image, content_target, style_targets,
                 content_weight, style_weight):
    """Total loss = content_weight * content loss
                  + style_weight   * style loss
                  + total variation (keeps the result smooth, no noise).
    """
    style_features, content_feature = get_features(extractor, image)

    content_loss = tf.reduce_mean(tf.square(content_feature - content_target))

    style_loss = 0.0
    for feature, target in zip(style_features, style_targets):
        style_loss += tf.reduce_mean(tf.square(gram_matrix(feature) - target))
    style_loss /= len(STYLE_LAYERS)

    tv_loss = tf.image.total_variation(image)
    total = (content_weight * content_loss
             + style_weight * style_loss
             + 30.0 * tv_loss)
    return total, content_loss, style_loss


def run_style_transfer(content_image, style_image, steps=200,
                       content_weight=1e4, style_weight=1e-2,
                       optimizer_name="adam", progress=None):
    """Main loop: gradient descent changes the pixels, step by step.

    This is the same gradient-descent idea as Lab 10 (Activities 4-6, 10),
    except the variable being updated is the output image, and we use
    tf.GradientTape to get the gradients. Adam is the default optimizer;
    SGD (the Lab 10 optimizer) can be selected with --optimizer sgd.
    """
    extractor = build_feature_extractor()

    # Targets: what the result should match.
    style_features, _ = get_features(extractor, style_image)
    style_targets = [gram_matrix(f) for f in style_features]
    _, content_target = get_features(extractor, content_image)

    # Start from a copy of the photo.
    image = tf.Variable(content_image, dtype=tf.float32)

    if optimizer_name == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=0.02)
    else:
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.02, beta_1=0.99, epsilon=1e-1)

    for step in range(1, steps + 1):
        with tf.GradientTape() as tape:
            total, c_loss, s_loss = compute_loss(
                extractor, image, content_target, style_targets,
                content_weight, style_weight)
        gradients = tape.gradient(total, image)
        optimizer.apply_gradients([(gradients, image)])
        image.assign(tf.clip_by_value(image, 0.0, 1.0))   # keep pixels valid

        if step % 20 == 0 or step == 1:
            print(f"Step {step}/{steps}  total loss = {float(total):.1f}  "
                  f"(content {float(c_loss):.3f}, style {float(s_loss):.4f})")
        if progress is not None:
            progress(step, steps, float(total))

    return image.numpy()


# ----------------------------------------------------------------------
# Step 4: save results
# ----------------------------------------------------------------------
def save_image(image, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pixels = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)
    print(f"Saved {path}")


def save_comparison(content, style, result, path):
    """One picture: Content | Style | Result, for report/presentation."""
    height = 360
    panels = []
    for img, label in [(content, "Content photo"), (style, "Style painting"),
                       (result, "Result")]:
        pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        pil = pil.resize((round(pil.width * height / pil.height), height))
        panels.append((pil, label))
    width = sum(p.width for p, _ in panels) + 16 * 4
    canvas = Image.new("RGB", (width, height + 50), (25, 25, 25))
    draw = ImageDraw.Draw(canvas)
    x = 16
    for panel, label in panels:
        canvas.paste(panel, (x, 10))
        draw.text((x + 4, height + 18), label, fill=(255, 255, 255))
        x += panel.width + 16
    canvas.save(path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Neural style transfer: repaint a photo in a painting's style.")
    parser.add_argument("--content", default="images/content-faisal-mosque.jpg",
                        help="Photo to repaint")
    parser.add_argument("--style", default="images/style-van-gogh.jpg",
                        help="Painting whose style we copy")
    parser.add_argument("--output", default="output/result.jpg")
    parser.add_argument("--size", type=int, default=256,
                        help="Image size in pixels (256 = fast on CPU)")
    parser.add_argument("--steps", type=int, default=300,
                        help="Gradient-descent steps (more = stronger style)")
    parser.add_argument("--content-weight", type=float, default=1e4)
    parser.add_argument("--style-weight", type=float, default=1e-2,
                        help="Higher = more painting, less photo")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    args = parser.parse_args()

    content = load_image(args.content, args.size)
    style = resize_to(load_image(args.style, args.size), content.shape)
    print(f"Content {content.shape[1]}x{content.shape[0]}, "
          f"style {style.shape[1]}x{style.shape[0]}, steps {args.steps}")

    # Lab 03 edge map, saved as evidence of the photo structure.
    edge_path = os.path.join(os.path.dirname(os.path.abspath(args.output)),
                             "content-edges.jpg")
    Image.fromarray(make_edge_map(content)).save(edge_path)
    print(f"Saved {edge_path}")

    result = run_style_transfer(
        content, style, steps=args.steps,
        content_weight=args.content_weight, style_weight=args.style_weight,
        optimizer_name=args.optimizer)

    save_image(result, args.output)
    save_comparison(content, style, result,
                    os.path.join(os.path.dirname(os.path.abspath(args.output)),
                                 "comparison.jpg"))


if __name__ == "__main__":
    main()
