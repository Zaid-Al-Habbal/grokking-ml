# %% [markdown]
# # A graphical example
#
# We'll cover building a basic model and plotting the decision boundary used from previous chapters.

# %%
# Imports

import pandas
import numpy
import matplotlib.pyplot as plt
import tensorflow
import tensorflow.keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.optimizers import SGD


# Lightweight replacement for missing local `_plotting` module.
# Defines the functions used elsewhere in the notebook:
#   _plotting.plot_scatter(...)
#   _plotting.plot_decision_boundary_2D(...)
class _PlottingHelpers:
    @staticmethod
    def plot_scatter(x, y, marker="o", **kwargs):
        """
        Simple wrapper around plt.scatter for consistency with original code.
        """
        plt.scatter(x, y, marker=marker, **kwargs)

    @staticmethod
    def plot_decision_boundary_2D(X, y, model, resolution=200, cmap="RdBu", alpha=0.5):
        """
        Plot a 2D decision boundary for a classifier `model`.
        - X: ndarray shape (n_samples, 2)
        - y: 1D labels array
        - model: keras model with predict() that returns either probabilities (n, C) or single-prob (n,) for binary
        """
        x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
        y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
        xx, yy = numpy.meshgrid(
            numpy.linspace(x_min, x_max, resolution),
            numpy.linspace(y_min, y_max, resolution),
        )
        grid = numpy.c_[xx.ravel(), yy.ravel()]

        preds = model.predict(grid, verbose=0)
        # Handle different output shapes:
        # - binary with single-prob output -> (n,)
        # - binary/multi with per-class probs -> (n, C)
        if preds.ndim == 1 or (preds.ndim == 2 and preds.shape[1] == 1):
            Z = (preds > 0.5).astype(int)
        else:
            Z = numpy.argmax(preds, axis=1)

        Z = Z.reshape(xx.shape)
        plt.contourf(xx, yy, Z, alpha=alpha, cmap=plt.get_cmap(cmap))

        # plot training points on top
        unique_labels = numpy.unique(y)
        markers = ["s", "^", "o", "x"]
        for i, lbl in enumerate(unique_labels):
            _m = markers[i % len(markers)]
            plt.scatter(
                X[numpy.array(y) == lbl, 0],
                X[numpy.array(y) == lbl, 1],
                marker=_m,
                edgecolor="k",
                label=str(lbl),
            )


_plotting = _PlottingHelpers()

# Setting random seeds to get reproducible results
numpy.random.seed(0)
tensorflow.random.set_seed(1)

# %%
# Read the dataset
data = pandas.read_csv("data/one_circle.csv", index_col=0)
columns_features = ["x_1", "x_2"]
column_label = "y"
features = data[columns_features].values
labels = data[column_label].values

_plotting.plot_scatter(data["x_1"][labels == 0], data["x_2"][labels == 0], marker="s")
_plotting.plot_scatter(data["x_1"][labels == 1], data["x_2"][labels == 1], marker="^")
plt.xlabel("x_1")
plt.ylabel("x_2")
plt.legend(["Happy", "Sad"])
plt.show()

# %% [markdown]
# ## Preprocessing
# We'll convert the label column to categorical to make it easier for the model to process. It also saves memory too.
# Pandas has a built-in function called factorize, which interprets the number of classes for us.
# Unlike keras.utils.to_categorical, this returns a 1D-array.

# %%
# Categorizing the output
series_labels, labels = pandas.factorize(data[column_label])

# %%
series_labels, labels

# %% [markdown]
# ## Model Structure
#
# We'll use a sequential model to add a few dense layers with the ReLu activation function. Why are we using sigmoid instead of softmax? It's also a common practice to add dropout. It is also a good idea to set our unit sizes as powers of 2, which was a trick for training slightly faster on GPUs. . We also use sparse_categorical_crossentropy since our labels are 1D.

# %%
# Building the model
num_units_penultimate = 2**6
model = Sequential()
model.add(Dense(2**7, activation="relu", input_shape=(features.shape[1],)))
model.add(Dropout(0.2))
model.add(Dense(num_units_penultimate, activation="relu"))
model.add(Dropout(0.2))
model.add(Dense(len(labels), activation="sigmoid"))  # two classes, else softmax

# Compiling the model
model.compile(
    loss="sparse_categorical_crossentropy",  # 1D labels, else categorical_crossentropy
    optimizer="adam",
    metrics=["accuracy"],
)
model.summary()

# %% [markdown]
# ## Training the Model
# It's a good practice to set your batch size equal to the number of penultimate neurons in your layer. Training accuracy will vary due to the stochastic nature of the model, but you can clearly see the loss going down and the accuracy going up.

# %%
# Training the model
history = model.fit(
    features, series_labels, epochs=100, batch_size=num_units_penultimate
)

# %%
_plotting.plot_decision_boundary_2D(features, series_labels, model)

# %%
