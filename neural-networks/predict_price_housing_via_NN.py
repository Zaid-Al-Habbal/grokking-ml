# %% [markdown]
# # Using a Regression Neural Network to Predict Housing Prices in Hyderabad

# %%
# imports
import matplotlib.pyplot as plt
import numpy
import pandas
import tensorflow
import tensorflow.keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LeakyReLU

# Setting random seeds to get reproducible results
numpy.random.seed(0)
tensorflow.random.set_seed(1)

# %%
# Helpers & Preprocessing Functions


def standardize(matrix):
    """
    Adds a tiny offset to prevent dividing by 0
    """
    offset = 1e-6
    mean = numpy.mean(matrix)
    std = numpy.std(matrix) + offset
    numerator = numpy.subtract(matrix, mean)

    return numpy.divide(numerator, std)


def process_housing(dataframe):
    """
    The columns appear to be categorical, so we won't scale
    The 9's appear to be NAN, so we'll drop those.
    """
    # Find any row with a 9
    mask_has_value = dataframe.iloc[:, :] == 9
    mask_has_value = mask_has_value.any(axis=1)

    return dataframe[~mask_has_value]


def process_features(dataframe):
    """
    Removes Location since it's text
    Standardizes non-categorical columns
    """
    columns_drop = ["Price", "Location"]
    columns_continuous = ["Area"]  # 'No. of Bedrooms'

    dataframe_p = dataframe.drop(columns=columns_drop)
    for column in columns_continuous:
        dataframe_p.loc[:, column] = standardize(dataframe_p[column])

    return dataframe_p


# %% [markdown]
# ## Loading and preprocessing the dataset
#
# The dataset has mostly binary columns (1 or 0), so we'll ignore the text column and scale area columns to help the model. Number of rooms can be treated as a categorical, so we'll leave it intact. Also, some data values are just filled with 9 that don't fit the pattern with the rest of the data. Without the dataset's documentation we can't do anything about it, so we'll drop them.

# %%
data_housing_raw = pandas.read_csv("data/Hyderabad.csv")
data_housing_raw.head()

# %%
data_housing_raw.tail()

# %%
data_housing = process_housing(data_housing_raw)
data_housing.head()

# %%
features = process_features(data_housing)
features.head()

# %%
column_label = "Price"
labels = data_housing[column_label].values
labels

# %% [markdown]
# ## Building and training the neural network
# We're using LeakyReLu again to prevent the zero ReLu problem. Notice the last layer is a single unit to ensure we're outputting a scalar (price in this context).
#
# Exercise: Check if the model can actually learn the data by passing in a single training point.

# %%
# Building the model

num_units_penultimate = 2**7
model = Sequential()
model.add(Dense(features.shape[1], input_shape=(features.shape[1],)))
model.add(LeakyReLU(alpha=0.01))
model.add(Dropout(0.2))
model.add(Dense(2**8))
model.add(LeakyReLU(alpha=0.01))
model.add(Dropout(0.2))
model.add(Dense(num_units_penultimate))
model.add(LeakyReLU(alpha=0.01))
model.add(Dropout(0.2))
model.add(Dense(1))  # predicting number

# Compiling the model. The metrics flag is added for the model to report the root mean squared error at each epoch.
model.compile(
    loss="mean_squared_error",
    optimizer="adam",
    metrics=[tensorflow.keras.metrics.RootMeanSquaredError()],
)
model.summary()

# %% [markdown]
# ## Training the model
#
# Despite our terrible loss, it IS going down :D. However, the error starts to taper off, which implies our model may not be complicated enough.

# %%
history = model.fit(
    features, labels, epochs=300, batch_size=num_units_penultimate, verbose=1
)

# %%
print("Min. Loss:", min(history.history["loss"]))
print("Min. Error:", min(history.history["root_mean_squared_error"]))

# %%
model.evaluate(features, labels)

# %% [markdown]
# # Visually checking the model's performance

# %%
array_predictions = model.predict(
    features
)  # The predictions are an array of 1point arrays (see the ravel function)

# %%
plt.figure(figsize=(10, 10))
plt.scatter(array_predictions.reshape(-1), labels, alpha=1, s=1)

# %%
# The array predictions
residuals = numpy.subtract(array_predictions.reshape(-1), labels)
plt.figure(figsize=(20, 10))
plt.scatter(range(len(residuals)), residuals, alpha=1, s=1)

# %%
