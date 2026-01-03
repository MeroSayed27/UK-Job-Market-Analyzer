import pandas as pd

data = pd.read_csv("data/your_file_name.csv")
# print(data.head())

# Remove empty rows
data = data.dropna()

# Normalize salary (just in case)
data['salary_gbp'] = data['salary_gbp'].astype(float)

# Split skills into a list
data['skills'] = data['skills'].apply(lambda x: [skill.strip() for skill in x.split(",")])

print(data.head())


import matplotlib.pyplot as plt

# Count top skills
from collections import Counter

all_skills = [skill for sublist in data['skills'] for skill in sublist]
skill_counts = Counter(all_skills)

# Plot top skills
plt.bar(skill_counts.keys(), skill_counts.values())
plt.xticks(rotation=45)
plt.title("Top Skills in UK Job Market")
plt.show()

from sklearn.linear_model import LinearRegression

# Feature: number of skills + experience_level encoded
data['experience_num'] = data['experience_level'].apply(lambda x: 1 if x=='Junior' else 2 if x=='Mid' else 3)
data['num_skills'] = data['skills'].apply(len)

X = data[['experience_num', 'num_skills']]
y = data['salary_gbp']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict on the same data (simple)
data['predicted_salary'] = model.predict(X)

print(data[['job_title', 'salary_gbp', 'predicted_salary']])
