# %% [markdown]
# # Building an Image Recognition Neural Network
#
# The model we'll build will use the classic MNIST dataset with handwritten numbers. We'll also cover how to construct a more robust model, make predictions, and get the meta data to determine how well the model actually performs.

# %%
from tensorflow import keras
import matplotlib.pyplot as plt

# %% [markdown]
# ## Reading the data
#
# The built-in dataset is already balanced, so we don't need to worry about stratifying classes to ensure equal representation between the splits. In practice, you could use something like Sklearn's train_test_split.

# %%
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
print(f"Training data shape: {x_train.shape}, Training labels shape: {y_train.shape}")

plt.imshow(x_train[5], cmap="Greys")
print("The label is", y_train[5])

# Plotting some examples of numbers
fig = plt.figure(figsize=(20, 20))
for i in range(5):
    ax = fig.add_subplot(1, 5, i + 1, xticks=[], yticks=[])
    ax.imshow(x_train[i], cmap="Greys")
    ax.set_title("Label:" + str(y_train[i]))


# %% [markdown]
# ## Pre-processing the data
#
# We'll have to reshape the data to make it train faster, and we'll also use the pandas.factorize to ensure we get the classes despite them being synonymous with numbers.

# %%
import pandas as pd

# Reshaping the features
num_columns = 28 * 28
x_train_reshaped = x_train.reshape(-1, num_columns)
x_test_reshaped = x_test.reshape(-1, num_columns)

# This isn't necessary since numbers are coincidentally the same as the class labels, but it's a good practice.
y_train_cat, y_train_labels = pd.factorize(y_train, sort=True)
y_test_cat, y_test_labels = pd.factorize(y_test, sort=True)

# The test and train are balanced so they should have the same number of classes
num_labels = len(set(list(y_train_labels) + list(y_test_labels)))
assert num_labels == 10

print(x_train_reshaped.shape)
print(y_train_cat.shape)
print(num_labels)


# %% [markdown]
# ## Model Structure
#
# We'll use a sequential model to add a few dense layers with the LeakyReLu activation function. ReLu is good, but it's prone to zeroing out. We'll once againt add dropout and set our unit sizes as powers of 2. We also use sparse_categorical_crossentropy since our labels are 1D.

# %%
from keras.layers import Dense, Dropout, LeakyReLU

# Building the model
num_units_penultimate = 2**6
model = keras.Sequential()
model.add(Dense(2**7, input_shape=(num_columns,)))
model.add(LeakyReLU(alpha=0.01))
model.add(Dropout(0.2))
model.add(Dense(num_units_penultimate))
model.add(LeakyReLU(alpha=0.01))
model.add(Dropout(0.2))
model.add(Dense(num_labels, activation="softmax"))  # two or more classes

# Compiling the model
model.compile(
    loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"]
)
model.summary()

# %% [markdown]
# ## Training the Model
# It's a good practice to set your batch size equal to the number of penultimate neurons in your layer. Training accuracy will vary due to the stochastic nature of the model, but you can clearly see the loss going down and the accuracy going up. We'll save the model to the history instance so we can get the metadata.

# %%
history = model.fit(
    x_train_reshaped,
    y_train_cat,
    epochs=10,
    batch_size=num_units_penultimate,
    verbose=1,
)

# %%
history.__dict__  # Neat trick to get class attributes

# %% [markdown]
# ## Making predictions
#
# We'll have the trained model return a matrix of predictions and use argmax to get the index with the highest probability to get the prediction in each row. For example, if there are 3 classes and the matrix has a row like [0.4, 0.1, 0.5], then the third class (index 2) will be the class our softmax produced.

# %%
matrix_predictions = model.predict(x_test_reshaped)
print(matrix_predictions.shape)  # the columns equals the number of classes
print("Matrix row of predictions:", matrix_predictions[0])

# %%
import numpy as np

predictions = [np.argmax(pred) for pred in matrix_predictions]
array_correct = predictions == y_test_cat

# %% [markdown]
# Sometimes we'll get it right

# %%
index_correct = np.where(array_correct == True)[0][0]  # Where returns tuple
plt.imshow(x_test[index_correct], cmap="Greys")
plt.xticks([])
plt.yticks([])
plt.show()
print("The label is", y_test_cat[index_correct])
print("The prediction is", predictions[index_correct])

# %% [markdown]
# Sometimes we'll get it wrong

# %%
index_incorrect = np.where(array_correct == False)[0][0]  # Where returns tuple
plt.imshow(x_test[index_incorrect], cmap="Greys")
plt.xticks([])
plt.yticks([])
plt.show()
print("The label is", y_test_cat[index_incorrect])
print("The prediction is", predictions[index_incorrect])

# %% [markdown]
# ## Finding the accuracy of the model on the test set

# %%
num_correct = array_correct.sum()  # True is 1 and False is 0.
print("The model is correct", num_correct, "times out of", len(y_test_cat))
print("The accuracy is", num_correct / len(y_test_cat))

# %%
