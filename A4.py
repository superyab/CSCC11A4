import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

# Load the data
SMALL_DATA = "wos_dataset/wos_small_200.csv"
MEDIUM_DATA = "wos_dataset/wos_medium_4000.csv"
LARGE_DATA = "wos_dataset/wos_large_12000.csv"
df = pd.read_csv(SMALL_DATA)

# Split the data into training and testing sets
X = df["Abstract"]
y = df["Y1"]

# Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=69)