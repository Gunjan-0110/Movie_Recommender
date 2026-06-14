# 🎬 Movie Recommender System

A content-based movie recommendation engine built with Python, scikit-learn, and Streamlit. Select any movie from a library of **4,800+ films** and instantly get 5 personalized recommendations — complete with movie posters fetched live from TMDB.

---

## 🚀 Live Demo

> Run locally using the steps in the [Getting Started](#-getting-started) section below.

---

## 📸 Screenshots

> Select a movie → Click Recommend → Get 5 similar movies with posters in seconds.

---

## 🧠 How It Works

This system uses **Content-Based Filtering** — recommendations are made based on the intrinsic features of movies, not user behaviour.

### Pipeline Overview

```
Raw Data (TMDB CSVs)
       ↓
Feature Extraction
  • Genres
  • Keywords
  • Top 3 Cast members
  • Director (from crew)
  • Movie Overview (plot)
       ↓
Tag Construction
  (all features combined into a single text blob per movie)
       ↓
Text Vectorization
  (CountVectorizer — Bag of Words, 5000 features)
       ↓
Cosine Similarity Matrix
  (4800 × 4800 pairwise similarity scores)
       ↓
Top-5 Nearest Neighbors
  (for any selected movie)
       ↓
Streamlit UI + TMDB Poster API
```

### Key Design Choices

| Choice | Reason |
|---|---|
| Bag of Words over TF-IDF | Avoids down-weighting rare but important genre/keyword tokens |
| Cosine Similarity | Measures angle between vectors, not magnitude — ideal for text |
| Stemming (Porter Stemmer) | Normalizes tokens (e.g., *loved* → *love*) to improve matching |
| Top 3 cast + Director only | Reduces noise from less-impactful cast members |

---

## 🗂️ Project Structure

```
movie-recommender-system/
│
├── app.py                          # Streamlit web application
├── movie-recommender-system.ipynb  # Full EDA + model training notebook
│
├── movie_dict.pkl                  # Preprocessed movie DataFrame (serialized)
├── similarity.pkl                  # Precomputed cosine similarity matrix
│
├── tmdb_5000_movies.csv            # TMDB movies dataset
└── tmdb_5000_credits.csv           # TMDB credits dataset (cast & crew)
```

---

## 📦 Dataset

- **Source**: [TMDB 5000 Movie Dataset on Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
- **Size**: 4,809 movies after merging and cleaning
- **Features used**: `genres`, `keywords`, `overview`, `cast`, `crew`

> **Note**: The raw CSV files (`tmdb_5000_movies.csv`, `tmdb_5000_credits.csv`) and the precomputed `similarity.pkl` (~176 MB) are too large for GitHub. Download instructions are below.

---

## ⚙️ Getting Started

### Prerequisites

- Python 3.8+
- A TMDB API key (free at [themoviedb.org](https://www.themoviedb.org/settings/api))

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/movie-recommender-system.git
cd movie-recommender-system
```

### 2. Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn requests
```

### 3. Download the required data files

Download the following files and place them in the project root:

| File | Source |
|---|---|
| `tmdb_5000_movies.csv` | [Kaggle TMDB Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) |
| `tmdb_5000_credits.csv` | [Kaggle TMDB Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) |
| `movie_dict.pkl` | Run the notebook to generate |
| `similarity.pkl` | Run the notebook to generate |

### 4. (Optional) Regenerate the model artifacts

Open and run `movie-recommender-system.ipynb` end-to-end. This will produce `movie_dict.pkl` and `similarity.pkl`.

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Data Processing | Pandas, NumPy |
| NLP & ML | scikit-learn (CountVectorizer, Cosine Similarity), NLTK (PorterStemmer) |
| Web App | Streamlit |
| Poster Images | TMDB REST API |
| Serialization | Pickle |

---

## 📊 Notebook Walkthrough

The Jupyter notebook (`movie-recommender-system.ipynb`) covers:

1. **Data Loading** — Reading and merging `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` on `title`
2. **Feature Selection** — Keeping only `id`, `title`, `overview`, `genres`, `keywords`, `cast`, `crew`
3. **Data Cleaning** — Dropping nulls, removing duplicates
4. **Feature Engineering**:
   - Parsing JSON strings in `genres`, `keywords`, `cast`, `crew` using `ast.literal_eval`
   - Extracting top 3 cast members
   - Extracting the Director from the crew list
   - Tokenizing the overview
   - Removing spaces within multi-word names (e.g., `Sam Worthington` → `SamWorthington`) to prevent false matches
5. **Tag Creation** — Concatenating all features into a single `tags` column per movie
6. **Vectorization** — `CountVectorizer` with 5000 max features and English stop words removed
7. **Similarity Computation** — Cosine similarity on the resulting sparse matrix
8. **Serialization** — Saving `movie_dict.pkl` and `similarity.pkl` for use in the app

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [TMDB](https://www.themoviedb.org/) for the dataset and poster API
- [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) for hosting the dataset
- [Streamlit](https://streamlit.io/) for making it effortless to build ML-powered web apps
