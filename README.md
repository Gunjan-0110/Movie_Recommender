# 🎬 Movie Recommender System

> A **content-based movie recommendation engine** built with Python, scikit-learn, NLTK, and Streamlit.  
> Pick any movie from a library of **4,800+ films** and instantly get **5 personalized recommendations** — complete with live posters fetched from the TMDB API.

---

## 📑 Table of Contents

1. [About the Project](#-about-the-project)
2. [How It Works](#-how-it-works)
3. [Project Structure](#-project-structure)
4. [Tech Stack](#-tech-stack)
5. [Dataset](#-dataset)
6. [Getting Started (Run Locally)](#-getting-started-run-locally)
   - [Step 1 — Clone the repository](#step-1--clone-the-repository)
   - [Step 2 — Set up a virtual environment](#step-2--set-up-a-virtual-environment)
   - [Step 3 — Install dependencies](#step-3--install-dependencies)
   - [Step 4 — Download the dataset](#step-4--download-the-dataset)
   - [Step 5 — Generate model artifacts](#step-5--generate-model-artifacts)
   - [Step 6 — Get a TMDB API key](#step-6--get-a-tmdb-api-key)
   - [Step 7 — Run the app](#step-7--run-the-app)
7. [Machine Learning Details](#-machine-learning-details)
8. [Notebook Walkthrough](#-notebook-walkthrough)
9. [Troubleshooting](#-troubleshooting)
10. [Contributing](#-contributing)
11. [License](#-license)

---

## 📌 About the Project

This project recommends movies that are **similar in content** to the one you select. Unlike collaborative filtering (which needs user ratings and behaviour data), content-based filtering works purely on what a movie *is* — its plot, genres, cast, director, and keywords.

**Key features:**
- 🎯 Recommends 5 movies similar to any movie you pick
- 🖼️ Fetches and displays live movie posters via the TMDB API
- 🧠 Uses NLP techniques — text vectorization + cosine similarity
- ⚡ Sub-second recommendations powered by a precomputed similarity matrix
- 🖥️ Clean, interactive Streamlit web UI — no frontend skills needed to run it

---

## 🧠 How It Works

### The Core Idea

Every movie is described by a combination of its plot summary, genres, keywords, top cast members, and director. We combine all of these into a single **"tag"** string per movie, then measure how similar every pair of movies is using cosine similarity.

When you pick a movie, the system simply looks up the 5 most similar movies from the precomputed matrix and returns them.

### Full Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                        Raw Data                         │
│   tmdb_5000_movies.csv  +  tmdb_5000_credits.csv        │
└───────────────────────────┬─────────────────────────────┘
                            │  Merge on 'title'
                            ▼
┌─────────────────────────────────────────────────────────┐
│                  Feature Selection                      │
│   id, title, overview, genres, keywords, cast, crew     │
└───────────────────────────┬─────────────────────────────┘
                            │  Clean + Parse JSON strings
                            ▼
┌─────────────────────────────────────────────────────────┐
│                  Feature Engineering                    │
│  • genres      → list of genre names                    │
│  • keywords    → list of keyword names                  │
│  • cast        → top 3 actor names only                 │
│  • crew        → Director name only                     │
│  • overview    → tokenized word list                    │
│                                                         │
│  Multi-word names collapsed:                            │
│  "Sam Worthington" → "SamWorthington"                   │
│  (prevents partial token matches across movies)         │
└───────────────────────────┬─────────────────────────────┘
                            │  Concatenate all features
                            ▼
┌─────────────────────────────────────────────────────────┐
│                   Tag Construction                      │
│  tags = overview + genres + keywords + cast + crew      │
│  → single lowercase string per movie                    │
│  → stemmed with NLTK PorterStemmer                      │
└───────────────────────────┬─────────────────────────────┘
                            │  CountVectorizer
                            ▼
┌─────────────────────────────────────────────────────────┐
│                Text Vectorization (BoW)                 │
│  • Max 5,000 features                                   │
│  • English stop words removed                           │
│  → Sparse matrix: (4806 movies × 5000 features)         │
└───────────────────────────┬─────────────────────────────┘
                            │  sklearn cosine_similarity
                            ▼
┌─────────────────────────────────────────────────────────┐
│             Cosine Similarity Matrix                    │
│         Shape: (4806 × 4806) float values               │
│  similarity[i][j] = how similar movie i is to movie j  │
└───────────────────────────┬─────────────────────────────┘
                            │  Saved as similarity.pkl
                            ▼
┌─────────────────────────────────────────────────────────┐
│                  Streamlit Web App                      │
│  1. User selects a movie from dropdown                  │
│  2. App looks up that movie's row in similarity matrix  │
│  3. Sorts by similarity score (descending)              │
│  4. Returns top 5 (excluding the movie itself)          │
│  5. Fetches poster images from TMDB API                 │
│  6. Displays titles + posters in a 5-column layout      │
└─────────────────────────────────────────────────────────┘
```

### Why Cosine Similarity?

Cosine similarity measures the **angle** between two vectors, not their magnitude. This means a short-overview movie and a long-overview movie that share the same key topics are ranked as similar — which is exactly what we want.

```
similarity = (A · B) / (|A| × |B|)

Range: 0 (completely different) → 1 (identical content)
```

### Why Bag of Words (BoW) over TF-IDF?

TF-IDF down-weights words that appear frequently across all documents. But for movies, genre words like `"Action"` or `"Horror"` appearing in many movies is important — it's how we match action movies to other action movies. BoW treats all term frequencies equally, giving better results for this use case.

### Why Stemming?

The NLTK `PorterStemmer` normalizes words to their root form before vectorization:
- `"loving"` → `"love"`, `"loved"` → `"love"`, `"loves"` → `"love"`

This ensures `"fight"` and `"fighting"` are treated as the same token, improving match quality.

---

## 🗂️ Project Structure

```
movie-recommender-system/
│
├── app.py                           # Streamlit web application (the UI)
├── movie-recommender-system.ipynb   # Jupyter notebook: EDA + model training
│
├── movie_dict.pkl                   # Preprocessed movies DataFrame (~2 MB)
│                                    # (generated by the notebook)
│
├── similarity.pkl                   # Cosine similarity matrix (~176 MB)
│                                    # ⚠️ NOT in repo — generate via notebook
│
├── tmdb_5000_movies.csv             # Raw movies data from TMDB
│                                    # ⚠️ NOT in repo — download from Kaggle
│
├── tmdb_5000_credits.csv            # Raw cast/crew data from TMDB
│                                    # ⚠️ NOT in repo — download from Kaggle
│
├── .gitignore                       # Excludes large files from Git
└── README.md                        # You are here
```

---

## 🛠️ Tech Stack

| Component | Tool / Library | Purpose |
|---|---|---|
| Language | Python 3.8+ | Core language |
| Data Processing | Pandas, NumPy | Loading, merging, cleaning data |
| NLP | NLTK (PorterStemmer) | Text normalization via stemming |
| ML | scikit-learn (CountVectorizer, cosine_similarity) | Vectorization + similarity |
| Web App | Streamlit | Interactive UI |
| Poster Images | TMDB REST API + `requests` | Fetching movie posters |
| Serialization | Pickle | Saving/loading model artifacts |
| Notebook | Jupyter Notebook | EDA and training pipeline |

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | [TMDB 5000 Movie Dataset — Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) |
| Files | `tmdb_5000_movies.csv` (metadata) + `tmdb_5000_credits.csv` (cast/crew) |
| Raw size | ~4,803 movies, merged to 4,809 rows (some title matches are duplicated) |
| After cleaning | 4,806 movies (3 rows dropped due to null overviews) |
| Features used | `genres`, `keywords`, `overview`, `cast` (top 3), `crew` (Director only) |

The two CSV files are joined on the `title` column. Only 7 of the original 23 columns are kept for building the model.

---

## 🚀 Getting Started (Run Locally)

Follow every step below in order. This guide works on **Windows, macOS, and Linux**.

---

### Step 1 — Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/Gunjan-0110/Movie_Recommender.git
cd Movie_Recommender
```

---

### Step 2 — Set up a virtual environment

A virtual environment keeps your project dependencies isolated from your system Python. This is optional but strongly recommended.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` appear at the start of your terminal prompt.

---

### Step 3 — Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn nltk requests
```

Then download the NLTK data needed for stemming:

```python
# Run this once in a Python shell or add it to the top of the notebook
import nltk
nltk.download('punkt')
```

Or just run it directly from the terminal:

```bash
python -c "import nltk; nltk.download('punkt')"
```

---

### Step 4 — Download the dataset

The raw CSV files are too large to store in this repo. Download them from Kaggle:

1. Go to: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Click **Download** (you need a free Kaggle account)
3. Unzip the downloaded archive
4. Place both files in the **project root folder**:
   - `tmdb_5000_movies.csv`
   - `tmdb_5000_credits.csv`

Your folder should now look like:
```
Movie_Recommender/
├── tmdb_5000_movies.csv    ✅
├── tmdb_5000_credits.csv   ✅
├── app.py
├── movie_dict.pkl
└── movie-recommender-system.ipynb
```

---

### Step 5 — Generate model artifacts

The `similarity.pkl` file (~176 MB) is not included in the repo because of GitHub's file size limit. You need to generate it by running the notebook.

**Option A — Run the notebook (recommended)**

1. Install Jupyter if you haven't already:
   ```bash
   pip install jupyter
   ```
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `movie-recommender-system.ipynb` in the browser tab that opens
4. Click **Kernel → Restart & Run All**
5. Wait for all cells to finish running (this may take a few minutes — the similarity computation is the slow step)
6. Two files will be created in the project folder:
   - `movie_dict.pkl` — the cleaned movie data
   - `similarity.pkl` — the 4806×4806 similarity matrix

**Option B — Run the notebook from the terminal (no browser)**

```bash
pip install nbconvert
jupyter nbconvert --to notebook --execute movie-recommender-system.ipynb
```

---

### Step 6 — Get a TMDB API key

The app fetches movie poster images from The Movie Database (TMDB) API. This is free.

1. Create a free account at https://www.themoviedb.org/signup
2. Go to **Settings → API** → **Create → Developer**
3. Fill in the form (use "Personal" as the app type, describe it as a personal project)
4. Copy your **API Key (v3 auth)**

Now open `app.py` and replace the API key on line 9:

```python
# Line 9 in app.py — replace with your own key
url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=YOUR_API_KEY_HERE&language=en-US"
```

> **Note:** The app will still work without a valid API key — it just won't show poster images. Movie titles and recommendations will display correctly regardless.

---

### Step 7 — Run the app

Make sure you're in the project root folder and your virtual environment is active, then run:

```bash
streamlit run app.py
```

Streamlit will start a local web server and automatically open the app in your browser at:

```
http://localhost:8501
```

**Using the app:**
1. Use the dropdown to search for and select any movie
2. Click the **Recommend** button
3. Five recommended movies will appear with their posters

---

## 🔬 Machine Learning Details

### Feature Extraction

Each movie's raw JSON columns are parsed using Python's `ast.literal_eval()` and transformed:

| Column | Raw Format | Extracted |
|---|---|---|
| `genres` | `[{"id": 28, "name": "Action"}, ...]` | `["Action", "Adventure"]` |
| `keywords` | `[{"id": 1463, "name": "culture clash"}, ...]` | `["cultureclash", "future"]` |
| `cast` | List of cast dicts | Top 3 actor names only |
| `crew` | List of crew dicts | Director name only (where `job == "Director"`) |
| `overview` | Plain text string | Tokenized word list |

### Tag Construction Example

For **Avatar (2009)**:

| Field | Value |
|---|---|
| overview | `["In", "the", "22nd", "century", "a", "paraplegic", ...]` |
| genres | `["Action", "Adventure", "Fantasy", "ScienceFiction"]` |
| keywords | `["cultureclash", "future", "spacewar", ...]` |
| cast | `["SamWorthington", "ZoeSaldana", "SigourneyWeaver"]` |
| crew | `["JamesCameron"]` |
| **tags** | `"In the 22nd century ... Action Adventure ... SamWorthington ... JamesCameron"` |

### Vectorization

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()
# Shape: (4806, 5000)
```

### Similarity Computation

```python
from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)
# Shape: (4806, 4806)
# similarity[i][j] = cosine similarity between movie i and movie j
```

### Recommendation Logic

```python
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    # Sort descending, skip index 0 (the movie itself)
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    return [movies.iloc[i[0]].title for i in movies_list]
```

---

## 📓 Notebook Walkthrough

The Jupyter notebook (`movie-recommender-system.ipynb`) is fully documented and runs top-to-bottom. Here's a summary of each section:

| Section | What it does |
|---|---|
| **Data Loading** | Reads both CSVs into DataFrames and previews their shapes and columns |
| **Merging** | Joins the movies and credits datasets on `title` (inner merge) |
| **Feature Selection** | Keeps only the 7 relevant columns: `id`, `title`, `overview`, `genres`, `keywords`, `cast`, `crew` |
| **Null Handling** | Drops 3 rows with missing overview text |
| **Duplicate Check** | Confirms 0 duplicates |
| **Genre/Keyword Parsing** | Custom `convert()` function uses `ast.literal_eval` to extract name lists from JSON strings |
| **Cast Parsing** | Custom `convert3()` function extracts only the top 3 cast member names |
| **Director Extraction** | Filters the crew list for entries where `job == "Director"` |
| **Name Collapsing** | Removes spaces from multi-word names to prevent cross-movie token bleed |
| **Tag Building** | Concatenates all features into a single `tags` string per movie |
| **Stemming** | Applies NLTK `PorterStemmer` to every token in every tag |
| **Vectorization** | Fits `CountVectorizer(max_features=5000)` on the tags corpus |
| **Similarity** | Computes the full cosine similarity matrix |
| **Serialization** | Saves `movie_dict.pkl` and `similarity.pkl` with pickle |

---

## 🛠️ Troubleshooting

**`FileNotFoundError: movie_dict.pkl` or `similarity.pkl` not found**
> You haven't run the notebook yet. Follow [Step 5](#step-5--generate-model-artifacts).

**`FileNotFoundError: tmdb_5000_movies.csv` not found**
> The CSV files aren't in the project folder. Follow [Step 4](#step-4--download-the-dataset).

**Posters not loading / showing "Poster not available"**
> Your TMDB API key is invalid or expired. Follow [Step 6](#step-6--get-a-tmdb-api-key) to get a new one.

**`ModuleNotFoundError: No module named 'streamlit'`**
> Your virtual environment isn't activated, or you didn't install dependencies. Re-run Step 2 and Step 3.

**`MemoryError` when computing similarity**
> The cosine similarity computation creates a 4806×4806 float64 matrix (~175 MB). You need at least 4 GB of RAM. Close other applications and try again.

**Streamlit app not opening in browser**
> Manually navigate to `http://localhost:8501` in your browser.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the project
2. Create your feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. Commit your changes:
   ```bash
   git commit -m "Add: your feature description"
   ```
4. Push to the branch:
   ```bash
   git push origin feature/your-feature-name
   ```
5. Open a **Pull Request** on GitHub

**Ideas for future improvements:**
- Add collaborative filtering using user ratings
- Deploy to Streamlit Cloud or Hugging Face Spaces for a public demo
- Add movie metadata display (release year, rating, genres) in the results
- Switch from CountVectorizer to TF-IDF for comparison

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [TMDB](https://www.themoviedb.org/) — for the dataset and the free poster API
- [Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) — for hosting the dataset
- [Streamlit](https://streamlit.io/) — for making ML-powered web apps effortless
- [scikit-learn](https://scikit-learn.org/) — for CountVectorizer and cosine_similarity
- [NLTK](https://www.nltk.org/) — for the PorterStemmer
