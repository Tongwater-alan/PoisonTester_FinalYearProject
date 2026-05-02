from keras.datasets import fashion_mnist
from keras.utils import to_categorical
from keras import layers, models

def create_model():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Use the same Fashion-MNIST data
(x_train, y_train), _ = fashion_mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_train = to_categorical(y_train, 10)

model = create_model()
print("Training quick model on Fashion-MNIST (x epochs)...")
model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=1)

model.save("fashion_model.h5")
print("✅ fashion_model.h5 saved!")
print("You can now upload this as a full Keras model in the UI")
# 1. 載入測試數據
_, (x_test, y_test) = fashion_mnist.load_data()
x_test_processed = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_test_categorical = to_categorical(y_test, 10)

# 2. 評估模型準確率
loss, accuracy = model.evaluate(x_test_processed, y_test_categorical, verbose=0)
print(f"\n📊 測試集準確率: {accuracy*100:.2f}%")

# 3. 進行單張圖片預測測試
import numpy as np
sample_idx = 0  # 測試第一張圖片
prediction = model.predict(x_test_processed[sample_idx:sample_idx+1])
predicted_label = np.argmax(prediction)

print(f"🔮 預測類別 ID: {predicted_label}")
print(f"實際類別 ID: {y_test[sample_idx]}")