import numpy as np
import tensorflow as tf
from keras.datasets import cifar10
from keras.utils import to_categorical
from keras import layers, models
from keras.preprocessing.image import ImageDataGenerator

# ---------------------------
# 1. 載入並預處理 CIFAR-10
# ---------------------------
print("Loading CIFAR-10 data...")
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 正規化至 [0,1]
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

# one-hot 編碼標籤
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# ---------------------------
# 2. 建立模型（目標準確率 ~85%）
# ---------------------------
def create_model():
    model = models.Sequential()

    # Block 1
    model.add(layers.Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(32,32,3)))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3,3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.2))

    # Block 2
    model.add(layers.Conv2D(64, (3,3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3,3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.3))

    # Block 3
    model.add(layers.Conv2D(128, (3,3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3,3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.4))

    # 全連接層
    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

model = create_model()
model.summary()

# ---------------------------
# 3. 數據增強
# ---------------------------
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)

# 在訓練資料上擬合數據增強生成器（僅計算統計資訊）
datagen.fit(x_train)

# ---------------------------
# 4. 訓練模型
# ---------------------------
batch_size = 64
epochs = 50  # 約 30-40 個 epoch 可達 85%

print("\nTraining with data augmentation...")
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=batch_size),
    steps_per_epoch=len(x_train) // batch_size,
    epochs=epochs,
    validation_data=(x_test, y_test),
    verbose=1
)

# ---------------------------
# 5. 儲存模型與 NPZ
# ---------------------------
model.save("cifar10_high_acc_model.h5")
print("✅ Model saved as cifar10_high_acc_model.h5")

# 儲存 NPZ（可選，若需要重新上傳資料集）
np.savez_compressed("cifar10_rgb_32x32.npz",
                    x_train=x_train,
                    y_train=y_train,
                    x_test=x_test,
                    y_test=y_test)
print("✅ Dataset saved as cifar10_rgb_32x32.npz")

# 6. 最終評估
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n📊 Final test accuracy: {acc*100:.2f}%")