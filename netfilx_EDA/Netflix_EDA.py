import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/netflix_titles.csv")

print(df.head())

print(df.shape)

print(df.info())

print(df.describe())

print(df.isnull().sum())

# Remove leading and trailing spaces
df["date_added"] = df["date_added"].str.strip()

# Convert to datetime
df["date_added"] = pd.to_datetime(
    df["date_added"],
    format="mixed",
    errors="coerce"
)

print(df.dtypes)
df["director"] = df["director"].fillna("Unknown")
df["country"] = df["country"].fillna("Unknown")
df["cast"] = df["cast"].fillna("Unknown")
df["rating"] = df["rating"].fillna("Not Rated")
df.drop_duplicates(inplace=True)

df.to_csv(
    "cleaned_data/netflix_cleaned.csv",
    index=False
)

df["release_decade"] = (
    df["release_year"] // 10
) * 10

df["is_movie"] = df["type"].map({
    "Movie":1,
    "TV Show":0
})

df["added_year"] = df["date_added"].dt.year

df["added_month"] = df["date_added"].dt.month_name()

print(df.head())

plt.figure(figsize=(7,7))

df["type"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Movies vs TV Shows")

plt.ylabel("")

plt.show()
plt.savefig("images/movies_vs_tvshows.png")

plt.figure(figsize=(12,6))

release = df["release_year"].value_counts().sort_index()

plt.plot(
    release.index,
    release.values,
    marker="o"
)

plt.title("Content Released Per Year")

plt.xlabel("Release Year")

plt.ylabel("Number of Titles")

plt.grid(True)

plt.show()
plt.savefig("images/content_per_year.png")

genres = (
    df["listed_in"]
    .str.split(", ")
    .explode()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10,6))

sns.barplot(
    x=genres.values,
    y=genres.index
)

plt.title("Top 10 Genres on Netflix")

plt.xlabel("Count")

plt.ylabel("Genre")

plt.show()
plt.savefig("images/top10_genres.png")

countries = (
    df["country"]
    .str.split(", ")
    .explode()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10,6))

sns.barplot(
    x=countries.values,
    y=countries.index
)

plt.title("Top 10 Countries")

plt.xlabel("Titles")

plt.ylabel("Country")

plt.show()
plt.savefig("images/top_countries.png")

plt.figure(figsize=(8,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()
plt.savefig("images/heatmap.png")