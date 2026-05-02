import numpy as np
from keras.datasets import fashion_mnist
from keras.utils import to_categorical

print("Downloading & preparing Fashion-MNIST...")
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test  = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

np.savez_compressed("fashion_test.npz",
                    x_train=x_train,
                    y_train=y_train,
                    x_test=x_test,
                    y_test=y_test)

print("✅ fashion_test.npz saved! (~25 MB compressed)")
print("Ready to upload in your Streamlit UI")