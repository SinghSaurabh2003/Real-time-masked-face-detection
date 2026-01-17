import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers

ACT = tf.nn.relu


def conv(x, filters, kernel_size, strides=1, padding='same', activation=ACT,
         name=None, weight_decay=0.0):
    """Helper for Conv2D + BN + Activation."""
    reg = regularizers.l2(weight_decay) if weight_decay and weight_decay > 0 else None
    x = layers.Conv2D(
        filters, kernel_size, strides=strides, padding=padding,
        kernel_regularizer=reg, use_bias=False, name=name
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn" if name else None)(x)
    if activation is not None:
        x = layers.Activation(activation, name=f"{name}_act" if name else None)(x)
    return x


def block35(x, scale=1.0, weight_decay=0.0, idx=0):
    prefix = f"Block35_{idx}_"
    b0 = conv(x, 32, 1, name=prefix + "b0_conv", weight_decay=weight_decay)

    b1 = conv(x, 32, 1, name=prefix + "b1_conv1", weight_decay=weight_decay)
    b1 = conv(b1, 32, 3, name=prefix + "b1_conv2", weight_decay=weight_decay)

    b2 = conv(x, 32, 1, name=prefix + "b2_conv1", weight_decay=weight_decay)
    b2 = conv(b2, 32, 3, name=prefix + "b2_conv2", weight_decay=weight_decay)
    b2 = conv(b2, 32, 3, name=prefix + "b2_conv3", weight_decay=weight_decay)

    mixed = layers.Concatenate(axis=-1, name=prefix + "concat")([b0, b1, b2])
    up = layers.Conv2D(x.shape[-1], 1, padding='same', name=prefix + "up_conv")(mixed)
    up = layers.Lambda(lambda t: t * scale, name=prefix + "scale")(up)
    x = layers.Add(name=prefix + "residual_add")([x, up])
    x = layers.Activation(ACT, name=prefix + "output_act")(x)
    return x


def block17(x, scale=1.0, weight_decay=0.0, idx=0):
    prefix = f"Block17_{idx}_"
    b0 = conv(x, 128, 1, name=prefix + "b0_conv", weight_decay=weight_decay)

    b1 = conv(x, 128, 1, name=prefix + "b1_conv1", weight_decay=weight_decay)
    b1 = conv(b1, 128, (1, 7), name=prefix + "b1_conv2", weight_decay=weight_decay)
    b1 = conv(b1, 128, (7, 1), name=prefix + "b1_conv3", weight_decay=weight_decay)

    mixed = layers.Concatenate(axis=-1, name=prefix + "concat")([b0, b1])
    up = layers.Conv2D(x.shape[-1], 1, padding='same', name=prefix + "up_conv")(mixed)
    up = layers.Lambda(lambda t: t * scale, name=prefix + "scale")(up)
    x = layers.Add(name=prefix + "residual_add")([x, up])
    x = layers.Activation(ACT, name=prefix + "output_act")(x)
    return x


def block8(x, scale=1.0, weight_decay=0.0, idx=0):
    prefix = f"Block8_{idx}_"
    b0 = conv(x, 192, 1, name=prefix + "b0_conv", weight_decay=weight_decay)

    b1 = conv(x, 192, 1, name=prefix + "b1_conv1", weight_decay=weight_decay)
    b1 = conv(b1, 192, (1, 3), name=prefix + "b1_conv2", weight_decay=weight_decay)
    b1 = conv(b1, 192, (3, 1), name=prefix + "b1_conv3", weight_decay=weight_decay)

    mixed = layers.Concatenate(axis=-1, name=prefix + "concat")([b0, b1])
    up = layers.Conv2D(x.shape[-1], 1, padding='same', name=prefix + "up_conv")(mixed)
    up = layers.Lambda(lambda t: t * scale, name=prefix + "scale")(up)
    x = layers.Add(name=prefix + "residual_add")([x, up])
    x = layers.Activation(ACT, name=prefix + "output_act")(x)
    return x


def reduction_a(x, k, l, m, n, weight_decay=0.0):
    b0 = conv(x, n, 3, strides=2, padding='valid', name="ReductionA_b0", weight_decay=weight_decay)

    b1 = conv(x, k, 1, name="ReductionA_b1_conv1", weight_decay=weight_decay)
    b1 = conv(b1, l, 3, name="ReductionA_b1_conv2", weight_decay=weight_decay)
    b1 = conv(b1, m, 3, strides=2, padding='valid', name="ReductionA_b1_conv3", weight_decay=weight_decay)

    b2 = layers.MaxPool2D(3, strides=2, padding='valid', name="ReductionA_pool")(x)

    out = layers.Concatenate(axis=-1, name="ReductionA_concat")([b0, b1, b2])
    return out


def reduction_b(x, weight_decay=0.0):
    b0 = conv(x, 256, 1, name="ReductionB_b0_conv1", weight_decay=weight_decay)
    b0 = conv(b0, 384, 3, strides=2, padding='valid', name="ReductionB_b0_conv2", weight_decay=weight_decay)

    b1 = conv(x, 256, 1, name="ReductionB_b1_conv1", weight_decay=weight_decay)
    b1 = conv(b1, 256, 3, strides=2, padding='valid', name="ReductionB_b1_conv2", weight_decay=weight_decay)

    b2 = conv(x, 256, 1, name="ReductionB_b2_conv1", weight_decay=weight_decay)
    b2 = conv(b2, 256, 3, name="ReductionB_b2_conv2", weight_decay=weight_decay)
    b2 = conv(b2, 256, 3, strides=2, padding='valid', name="ReductionB_b2_conv3", weight_decay=weight_decay)

    b3 = layers.MaxPool2D(3, strides=2, padding='valid', name="ReductionB_pool")(x)

    out = layers.Concatenate(axis=-1, name="ReductionB_concat")([b0, b1, b2, b3])
    return out


def build_inception_resnet_v1(input_shape=(160, 160, 3),
                              bottleneck_layer_size=128,
                              num_classes=None,
                              dropout_keep_prob=0.8,
                              weight_decay=0.0):
    """Builds Inception-ResNet V1 with stable final Dense layer."""
    inputs = layers.Input(shape=input_shape, name='input_image')

    x = conv(inputs, 32, 3, strides=2, padding='valid', name='Conv2d_1a_3x3', weight_decay=weight_decay)
    x = conv(x, 32, 3, padding='valid', name='Conv2d_2a_3x3', weight_decay=weight_decay)
    x = conv(x, 64, 3, name='Conv2d_2b_3x3', weight_decay=weight_decay)
    x = layers.MaxPool2D(3, strides=2, padding='valid', name='MaxPool_3a_3x3')(x)
    x = conv(x, 80, 1, padding='valid', name='Conv2d_3b_1x1', weight_decay=weight_decay)
    x = conv(x, 192, 3, padding='valid', name='Conv2d_4a_3x3', weight_decay=weight_decay)
    x = conv(x, 256, 3, strides=2, padding='valid', name='Conv2d_4b_3x3', weight_decay=weight_decay)

    for i in range(5):
        x = block35(x, scale=0.17, weight_decay=weight_decay, idx=i)

    x = reduction_a(x, 192, 192, 256, 384, weight_decay=weight_decay)

    for i in range(10):
        x = block17(x, scale=0.10, weight_decay=weight_decay, idx=i)

    x = reduction_b(x, weight_decay=weight_decay)

    for i in range(5):
        x = block8(x, scale=0.20, weight_decay=weight_decay, idx=i)

    x = block8(x, scale=1.0, weight_decay=weight_decay, idx="final")

    x = layers.GlobalAveragePooling2D(name='AvgPool_1a_8x8')(x)
    x = layers.Dropout(1.0 - dropout_keep_prob, name="Dropout")(x)
    prelogits = layers.Flatten(name='PreLogitsFlatten')(x)

    # Bottleneck layer (embeddings)
    bottleneck = layers.Dense(
        bottleneck_layer_size,
        activation=None,
        name='Bottleneck',
        kernel_regularizer=regularizers.l2(weight_decay) if weight_decay else None
    )(prelogits)
    embeddings = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1), name='embeddings')(bottleneck)

    # Classification logits (for training)
    if num_classes is None:
        raise ValueError("❌ You must specify num_classes when building Inception-ResNet V1.")

    logits = layers.Dense(
        num_classes,
        activation=None,
        kernel_initializer=tf.keras.initializers.HeNormal(),
        bias_initializer=tf.keras.initializers.Zeros(),
        name='logits_dense'
    )(bottleneck)

    # Safety clamp to prevent NaNs
    logits = layers.Lambda(lambda t: tf.clip_by_value(t, -15.0, 15.0), name="logits")(logits)

    model = Model(inputs=inputs, outputs=[logits, embeddings], name='inception_resnet_v1')
    return model


if __name__ == '__main__':
    # example sanity check
    model = build_inception_resnet_v1(input_shape=(112, 112, 3), bottleneck_layer_size=512, num_classes=10565)
    model.summary()
