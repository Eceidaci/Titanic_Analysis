import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

if not os.path.exists("../plots"):
    os.makedirs("../plots")

df = pd.read_csv("data/train.csv")

# First 5 Rows
first_5_rows = df.head()
print(first_5_rows)

# Overall Information
df.info()

# Replacing NaN Values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop(columns=["Cabin"], inplace=True)


# Overall Survival Rate on the Titanic
survival_rate = df["Survived"].value_counts()

plt.figure(figsize=(6,6))
plt.pie(
    survival_rate,
    labels=['Did Not Survive', 'Survived'],
    autopct='%1.1f%%',
    colors=['orange', 'lightgreen'],
    startangle=90
)
plt.title("Overall Survival Rate on the Titanic")
plt.savefig("plots/overall_survival_rate.png", dpi=300, bbox_inches="tight")
plt.show()

# Survival Rate(%) by Gender
survival_rate_by_gender = df.groupby("Sex")["Survived"].mean().reset_index()
survival_rate_by_gender["Survived"] = survival_rate_by_gender["Survived"] * 100

plt.figure(figsize=(6,4))
sns.barplot(
    data=survival_rate_by_gender,
    hue="Sex",
    x="Sex",
    y="Survived",
    palette="viridis"
)
plt.title("Survival Rate(%) by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate(%)")
plt.savefig("plots/survival_rate_by_gender.png", dpi=300, bbox_inches="tight")
plt.show()

# Age Distribution by Survival Status
plt.figure(figsize=(8,6))
sns.boxplot(
    hue="Survived",
    x="Survived",
    y='Age',
    data=df,
    legend=False,
    palette=['lightcoral', 'lightgreen']
)
plt.xticks([0,1], ['Did Not Survive', 'Survived'])
plt.ylabel("Age")
plt.title("Age Distribution by Survival Status")
plt.savefig("plots/age_dist_by_survival.png", dpi=300, bbox_inches="tight")
plt.show()

# Fare Distribution by Survival Status
plt.figure(figsize=(8,6))
sns.boxplot(
    hue="Survived",
    x="Survived",
    y='Fare',
    data=df,
    legend=False,
    palette="Set2"
)
plt.ylabel("Fare ($)")
plt.xticks([0,1], ['Did Not Survive', 'Survived'])
plt.title("Fare Distribution by Survival Status")
plt.savefig("plots/fare_dist_by_survival.png", dpi=300, bbox_inches="tight")
plt.show()

# Survival Count by Embarkation Port
plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Embarked", hue="Survived", palette=["lightcoral", "lightgreen"])
plt.title("Survival Count by Embarkation Port")
plt.xlabel("Embarkation Port (C = Cherbourg, Q = Queenstown, S = Southampton)")
plt.ylabel("Passenger Count")
plt.legend(["Did Not Survive", "Survived"])
plt.savefig("plots/survival_count_by_embark.png", dpi=300, bbox_inches="tight")
plt.show()

# Passenger Count Traveling Alone or With Family
df["Family_Size"] = df["SibSp"] + df["Parch"]
df["Travel_Situation"] = df["Family_Size"].apply(lambda x: "Alone" if x == 0 else "With Family")

plt.figure(figsize=(8,5))
sns.countplot(data=df, x="Travel_Situation",  hue="Survived", palette=["#3498db", "#9b59b6"])
plt.xlabel("Travel Situation")
plt.ylabel("Passenger Count")
plt.title("Passengers Traveling Alone vs With Family by Survival Status")
plt.legend(title="Survived", labels=["Did Not Survive", "Survived"])
plt.savefig("plots/pass_count_family_situation.png", dpi=300, bbox_inches="tight")
plt.show()

# Survival Rate(%) by Age Groups
def grouping(x):
    if x <= 17.:
        return "Child"
    elif x < 35.:
        return "Young"
    else:
        return "Old"
df["Age_Groups"] = df["Age"].apply(grouping)
survival_rate_by_age = df.groupby("Age_Groups")["Survived"].mean().reset_index()
survival_rate_by_age["Survived"] = survival_rate_by_age["Survived"] * 100

plt.figure(figsize=(8,5))
sns.barplot(
    data=survival_rate_by_age,
    hue="Age_Groups",
    x="Age_Groups",
    y="Survived",
    palette="Greens"
)
plt.xlabel("Age Groups")
plt.ylabel("Survival Rate (%)")
plt.title("Survival Rate(%) by Age Group")
plt.savefig("plots/survival_rate_by_age_groups.png", dpi=300, bbox_inches="tight")
plt.show()

# Gender + Class combination count analysis (e.g., 1st class female, 3rd class male, etc.)
df["Pclass"] = df["Pclass"].astype("string")
def comb(c):
    if c == "1":
        return "1st class "
    elif c == "2":
        return "2nd class "
    else:
        return "3rd class "
df["Class_and_Gender"] = df["Pclass"].apply(comb) + df["Sex"]

plt.figure(figsize=(10,5))
sns.countplot(data=df, x="Class_and_Gender",  hue="Survived", palette=["#e74c3c", "#2ecc71"])
plt.xlabel("Class and Gender Combination")
plt.ylabel("Passenger Count")
plt.title("Survival Count by Gender and Class Combination")
plt.legend(title="Survived", labels=["Did Not Survive", "Survived"])
plt.savefig("plots/survival_count_by_gender_and_class_comb.png", dpi=300, bbox_inches="tight")
plt.show()

# Gender + Class combination rate analysis (e.g., 1st class female, 3rd class male, etc.)
survival_rates = df.groupby("Class_and_Gender")["Survived"].mean().reset_index()
survival_rates["Survived"] = survival_rates["Survived"] * 100

plt.figure(figsize=(10,5))
sns.barplot(
    data=survival_rates,
    hue="Class_and_Gender",
    x="Class_and_Gender",
    y="Survived",
    palette="viridis"
)

plt.xlabel("Class and Gender Combination")
plt.ylabel("Survival Rate (%)")
plt.title("Survival Rate(%) by Gender and Class Combination")
plt.savefig("plots/survival_rate_by_gender_and_class_comb.png", dpi=300, bbox_inches="tight")
plt.show()

# Gender-based survival rates(%) by port
gender_based_survival_by_port = df.groupby(["Embarked", "Sex"])["Survived"].mean().reset_index()
gender_based_survival_by_port["Survived"] = gender_based_survival_by_port["Survived"] * 100

plt.figure(figsize=(10,5))
sns.barplot(
    data=gender_based_survival_by_port,
    hue="Sex",
    x="Embarked",
    y="Survived",
    palette="Set1"
)

plt.title("Survival Rate(%) by Embarkation Port and Gender")
plt.ylabel("Survival Rate (%)")
plt.xlabel("Embarkation Port")
plt.legend(title="Gender")
plt.savefig("plots/survival_rate_by_embark_and_gender.png", dpi=300, bbox_inches="tight")
plt.show()

# Is there any difference in the survival of single people, small families, and large families?
df["Total_Family_Situation"] = df["Family_Size"] + 1
def name(x):
    if x == 1:
        return "Single"
    elif x <= 3:
        return "Small Family"
    else:
        return "Large Family"
df["Total_Family_Situation"] = df["Total_Family_Situation"].apply(name)

family_survival_rate = df.groupby("Total_Family_Situation")["Survived"].mean().reset_index()
family_survival_rate["Survived"] *= 100

plt.figure(figsize=(8,6))
sns.barplot(data=family_survival_rate, x="Total_Family_Situation", hue="Total_Family_Situation", y="Survived", palette=['#FF5733', '#FFB933', '#99e2b4'])

plt.title("Survival Rate(%) by Family Situation")
plt.xlabel("Family Situation")
plt.ylabel("Survival Rate (%)")
plt.savefig("plots/survival_rate_by_total_family_situ.png", dpi=300, bbox_inches="tight")
plt.show()

# Fare Distribution by Class and Survival Status
plt.figure(figsize=(10,6))
sns.boxplot(data=df, hue="Survived", x="Pclass", y="Fare", palette=["#e74c3c", "#2ecc71"])
plt.ylim(0, 300)
plt.title("Fare Distribution by Class and Survival Status")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.legend(title="Survived", labels=["Did Not Survive", "Survived"])
plt.savefig("plots/fare_dist_by_class_and_survival.png", dpi=300, bbox_inches="tight")
plt.show()

# Survival Rate(%) by Passenger Title
df["Title"] = df["Name"].str.extract(r' ([A-Za-z]+)\.', expand=False)
print(f'Titles in Passenger names: {df["Title"].unique()}')
df["Title"] = df["Title"].replace(
    ['Mlle','Ms'], 'Miss'
)
df["Title"] = df["Title"].replace(
    ['Mme'], 'Mrs'
)
df["Title"] = df["Title"].replace(
    ['Countess','Lady','Dona'], 'Lady'
)
df["Title"] = df["Title"].replace(
    ['Sir','Jonkheer','Don'], 'Sir'
)
df["Title"] = df["Title"].replace(
    ['Capt','Col','Major','Dr','Rev'], 'Officer'
)
title_survival = df.groupby("Title")["Survived"].mean().reset_index()
title_survival["Survived"] *= 100

plt.figure(figsize=(10,8))
sns.barplot(data=title_survival, x="Title", hue="Title", y="Survived", palette="Set3")
plt.title("Survival Rate by Passenger Title")
plt.xlabel("Passenger Title")
plt.ylabel("Survival Rate(%)")
plt.savefig("plots/survival_rate_by_title.png", dpi=300, bbox_inches="tight")
plt.show()
