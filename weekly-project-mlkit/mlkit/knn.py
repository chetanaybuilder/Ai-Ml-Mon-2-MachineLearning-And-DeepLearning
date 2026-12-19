"""K-nearest neighbors classifier."""

#importing numpy for calculations
import numpy as np

#creating a training funcion
def train_Knn(X, y):
    return X, y

#creating a predicrion function

def prediction(X_train, y_train, X_test, k=3):

    #calculating the distance
    distances = np.sqrt(np.sum((X_train - X_test) ** 2, axis=1))

    #calculate nearest indices
    nearest_indices = np.argsort(distances)[:k]

    # Predict the class that appears most often among the nearest neighbors.
    labels, counts = np.unique(y_train[nearest_indices], return_counts=True)

    return labels[np.argmax(counts)]
