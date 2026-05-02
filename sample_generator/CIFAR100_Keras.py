import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks, layers, models, regularizers  # type: ignore[reportMissingImports]
from tensorflow.keras.datasets import cifar100  # type: ignore[reportMissingImports]
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[reportMissingImports]
from tensorflow.keras.utils import to_categorical  # type: ignore[reportMissingImports]


SEED = 42
NUM_CLASSES = 100
VAL_RATIO = 0.1
BATCH_SIZE = 64
EPOCHS = 90
INITIAL_LR = 1e-3
WEIGHT_DECAY = 1e-4
KERNEL_L2 = 1e-4
LABEL_SMOOTHING = 0.1

BEST_MODEL_PATH = Path("cifar100_best.keras")
NATIVE_MODEL_PATH = Path("cifar100_high_acc_model.keras")
LEGACY_MODEL_PATH = Path("cifar100_high_acc_model.h5")
DATASET_PATH = Path("cifar100_rgb_32x32.npz")

np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_and_split_data():
	print("Loading CIFAR-100 data...")
	(x_train_full, y_train_full), (x_test, y_test) = cifar100.load_data(label_mode="fine")

	x_train_full = x_train_full.astype("float32") / 255.0
	x_test = x_test.astype("float32") / 255.0

	y_train_int = y_train_full.reshape(-1)
	y_test_int = y_test.reshape(-1)

	x_train, x_val, y_train_split, y_val_split = train_test_split(
		x_train_full,
		y_train_int,
		test_size=VAL_RATIO,
		random_state=SEED,
		stratify=y_train_int,
	)

	y_train = to_categorical(y_train_split, NUM_CLASSES)
	y_val = to_categorical(y_val_split, NUM_CLASSES)
	y_test = to_categorical(y_test_int, NUM_CLASSES)
	y_train_full = to_categorical(y_train_int, NUM_CLASSES)

	return x_train, y_train, x_val, y_val, x_test, y_test, x_train_full, y_train_full


def residual_block(x, filters, dropout_rate):
	shortcut = x

	x = layers.Conv2D(
		filters,
		(3, 3),
		padding="same",
		use_bias=False,
		kernel_regularizer=regularizers.l2(KERNEL_L2),
	)(x)
	x = layers.BatchNormalization()(x)
	x = layers.Activation("swish")(x)

	x = layers.Conv2D(
		filters,
		(3, 3),
		padding="same",
		use_bias=False,
		kernel_regularizer=regularizers.l2(KERNEL_L2),
	)(x)
	x = layers.BatchNormalization()(x)

	if shortcut.shape[-1] != filters:
		shortcut = layers.Conv2D(
			filters,
			(1, 1),
			padding="same",
			use_bias=False,
			kernel_regularizer=regularizers.l2(KERNEL_L2),
		)(shortcut)
		shortcut = layers.BatchNormalization()(shortcut)

	x = layers.Add()([x, shortcut])
	x = layers.Activation("swish")(x)
	x = layers.MaxPooling2D((2, 2))(x)
	x = layers.Dropout(dropout_rate)(x)
	return x


def create_model(steps_per_epoch):
	inputs = layers.Input(shape=(32, 32, 3))

	x = layers.Conv2D(
		64,
		(3, 3),
		padding="same",
		use_bias=False,
		kernel_regularizer=regularizers.l2(KERNEL_L2),
	)(inputs)
	x = layers.BatchNormalization()(x)
	x = layers.Activation("swish")(x)

	x = residual_block(x, filters=64, dropout_rate=0.15)
	x = residual_block(x, filters=128, dropout_rate=0.25)
	x = residual_block(x, filters=256, dropout_rate=0.35)

	x = layers.Conv2D(
		384,
		(3, 3),
		padding="same",
		use_bias=False,
		kernel_regularizer=regularizers.l2(KERNEL_L2),
	)(x)
	x = layers.BatchNormalization()(x)
	x = layers.Activation("swish")(x)
	x = layers.GlobalAveragePooling2D()(x)
	x = layers.Dropout(0.4)(x)
	outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

	model = models.Model(inputs=inputs, outputs=outputs, name="cifar100_residual_cnn")

	learning_rate_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
		initial_learning_rate=INITIAL_LR,
		first_decay_steps=max(steps_per_epoch * 10, 1),
		t_mul=2.0,
		m_mul=0.85,
		alpha=0.1,
	)
	optimizer = tf.keras.optimizers.AdamW(
		learning_rate=learning_rate_schedule,
		weight_decay=WEIGHT_DECAY,
	)

	model.compile(
		optimizer=optimizer,
		loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
		metrics=[
			tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
			tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_accuracy"),
		],
	)
	return model


def build_callbacks():
	return [
		callbacks.ModelCheckpoint(
			filepath=str(BEST_MODEL_PATH),
			monitor="val_accuracy",
			mode="max",
			save_best_only=True,
			verbose=1,
		),
		callbacks.EarlyStopping(
			monitor="val_accuracy",
			mode="max",
			patience=18,
			restore_best_weights=True,
			verbose=1,
		),
	]


def save_model_artifacts(model):
	model.save(str(NATIVE_MODEL_PATH))
	print(f"Native Keras model saved as {NATIVE_MODEL_PATH.name}")

	absl_logger = logging.getLogger("absl")
	previous_level = absl_logger.level
	try:
		absl_logger.setLevel(logging.ERROR)
		model.save(str(LEGACY_MODEL_PATH))
	finally:
		absl_logger.setLevel(previous_level)

	print(f"Legacy H5 model saved as {LEGACY_MODEL_PATH.name}")


def main():
	x_train, y_train, x_val, y_val, x_test, y_test, x_train_full, y_train_full = load_and_split_data()

	train_datagen = ImageDataGenerator(
		rotation_range=20,
		width_shift_range=0.125,
		height_shift_range=0.125,
		horizontal_flip=True,
		zoom_range=0.15,
		fill_mode="nearest",
	)

	steps_per_epoch = max(1, len(x_train) // BATCH_SIZE)
	model = create_model(steps_per_epoch=steps_per_epoch)
	model.summary()

	print("\nTraining with stronger augmentation and cosine-decay AdamW...")
	history = model.fit(
		train_datagen.flow(x_train, y_train, batch_size=BATCH_SIZE, shuffle=True, seed=SEED),
		steps_per_epoch=steps_per_epoch,
		epochs=EPOCHS,
		validation_data=(x_val, y_val),
		callbacks=build_callbacks(),
		verbose=1,
	)

	best_model = tf.keras.models.load_model(str(BEST_MODEL_PATH))
	save_model_artifacts(best_model)

	np.savez_compressed(
		DATASET_PATH,
		x_train=x_train_full,
		y_train=y_train_full,
		x_test=x_test,
		y_test=y_test,
	)
	print(f"Dataset saved as {DATASET_PATH.name}")

	eval_loss, eval_acc, eval_top5 = best_model.evaluate(x_test, y_test, verbose=0)
	best_val_acc = max(history.history.get("val_accuracy", [0.0]))
	print(f"\nBest validation accuracy: {best_val_acc * 100:.2f}%")
	print(f"Final test accuracy: {eval_acc * 100:.2f}%")
	print(f"Final test top-5 accuracy: {eval_top5 * 100:.2f}%")


if __name__ == "__main__":
	main()
