# Sleep Disorder Prediction using Decision Tree and Random Forest

#Import necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


#Load the Dataset
df=pd.read_csv("D:\\sleep\\Sleep_health_and_lifestyle_dataset.csv")
#view the first five row
df.head()

print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
df.describe(include='all')

#removing the missing values
df.dropna(inplace=True)


#Encode Categorical Variables
le=LabelEncoder()

df['Gender']=le.fit_transform(df['Gender'])
df['Occupation']=le.fit_transform(df['Occupation'])
df['BMI Category']=le.fit_transform(df['BMI Category'])  
df['Sleep Disorder']=le.fit_transform(df['Sleep Disorder'])  


#select Features and Target
features=['BMI Category', 'Physical Activity Level', 'Sleep Duration']
X=df[features]
y=df['Sleep Disorder']


#Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 42)


#Train Decision Tree Classifier
dt_model=DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
dt_pred=dt_model.predict(X_test)


#Evaluate Decision Tree
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print("Classification Report:\n", classification_report(y_test, dt_pred))


#Train Random Forest Classifier
rf_model=RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred=rf_model.predict(X_test)


#Evaluate Random Forest 
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("Classification Report:\n", classification_report(y_test, rf_pred))  


#Feature Importance Visualization
feature_importance=pd.Series(rf_model.feature_importances_, index=features)
feature_importance.plot(kind='barh', title='Feature Importance(Random Forest)', color='skyblue')
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.grid(True)
plt.show()


#save model using pickle
with open("D:\\sleep\\sleep_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)
print("Model saved")
