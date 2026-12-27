import numpy as np, tensorflow as tf, matplotlib
from PIL import Image

LAYER = {"CNN": "last_conv", "MobileNetV2": "block_13_expand_relu"}

def gradcam(model, img):
    """img: array uint8 (96,96,3). Hasil: (overlay, probabilitas 43 kelas)."""
    g = tf.keras.Model(model.inputs, [model.get_layer(LAYER[model.name]).output, model.output])
    with tf.GradientTape() as tape:
        conv, out = g(img[None].astype("float32"), training=False)
        out = out[0] if isinstance(out, (list, tuple)) else out
        skor = tf.math.log(out[:, int(tf.argmax(out[0]))] + 1e-8)
    bobot = tf.reduce_mean(tape.gradient(skor, conv), axis=(1, 2))
    peta = tf.nn.relu(tf.reduce_sum(conv[0] * bobot[0], axis=-1)).numpy()
    peta = np.uint8(255 * peta / (peta.max() + 1e-8))
    peta = np.array(Image.fromarray(peta).resize((96, 96), Image.BILINEAR))
    warna = matplotlib.colormaps["jet"](peta / 255.0)[..., :3] * 255
    return np.uint8(0.6 * img + 0.4 * warna), out[0].numpy()
