## 🧠 Text Classification of arXiv Abstracts

Classify scientific paper abstracts from the arXiv dataset (arxiv-abstracts-large) into topics such as "cs", "math", "physics", and more. This project demonstrates a complete text classification workflow using both supervised and unsupervised learning, paired with multiple text vectorization strategies.

### 🧠 Introduction

This repository explores core Natural Language Processing and Machine Learning concepts:
- **Text classification**: Assign a topic label to each abstract.
- **Clustering**: Group abstracts into topics without ground-truth labels.
- **Supervised vs. Unsupervised**: Compare performance and behavior across paradigms.

Algorithms implemented:
- **Supervised**: K-Nearest Neighbors (KNN), Decision Tree, Naive Bayes
- **Unsupervised**: KMeans

Vectorization methods:
- **Bag of Words (BoW)**
- **TF-IDF**
- **Pre-trained sentence embeddings** via SentenceTransformers

### 🧱 Project Structure

```text
topic_modeling/
├── data/                # Dataset loading & filtering
│   └── load_dataset.py
├── preprocessing/       # Text cleaning & label extraction
│   └── preprocess.py
├── vectorizers/         # BoW, TF-IDF, Embedding vectorization
│   ├── bag_of_words.py
│   ├── tfidf.py
│   └── embedding.py
├── models/              # Training & inference for ML models
│   ├── decision_tree.py
│   ├── kmeans.py
│   ├── knn.py
│   └── naive_bayes.py
├── evaluation/          # Metrics & confusion matrix plotting
│   ├── metrics.py
│   └── plot_confusion.py
├── utils/               # Label encoding & mapping
│   └── label_mapping.py
├── pdf/
│   └── Figures/         # Saved confusion matrices
├── embedding_vectorizer.py
├── main.py              # Main execution script
└── original_code.py
```

### ⚙️ Setup Instructions

- **Python**: 3.10+ recommended
- **Virtual environment** (recommended):

```bash
python -m venv .venv
source .venv/bin/activate    # macOS/Linux
# On Windows: .venv\\Scripts\\activate
```

- **Install dependencies**:

```bash
pip install -U pip
pip install -r requirements.txt
```

- **Optional (GPU for faster embeddings)**: If you have a compatible GPU, install a CUDA-enabled PyTorch build and SentenceTransformers accordingly.

### 🚀 How to Run

The pipeline performs: load dataset → preprocess → vectorize → train/evaluate.

```bash
python main.py
```

What happens under the hood:
- Loads and filters arXiv abstracts in `data/load_dataset.py`.
- Cleans text and extracts labels in `preprocessing/preprocess.py`.
- Vectorizes texts using one of: BoW (`vectorizers/bag_of_words.py`), TF-IDF (`vectorizers/tfidf.py`), or pre-trained embeddings (`vectorizers/embedding.py` or `embedding_vectorizer.py`).
- Trains models from `models/` (KNN, Decision Tree, Naive Bayes) or clusters with `models/kmeans.py`.
- Computes metrics and saves confusion matrices via `evaluation/`.

You can tweak model/vectorizer choices and hyperparameters inside the corresponding modules and/or `main.py`.

### 📊 Output

- **Metrics** (e.g., accuracy) are printed to the console.
- **Confusion matrices** are saved as PDF files under `pdf/Figures/` (e.g., `knn_bow_confusion_matrix.pdf`, `knn_tfidf_confusion_matrix.pdf`, `knn_embeddings_confusion_matrix.pdf`).

### 📚 Technologies Used

- **Hugging Face Datasets**: data access and handling
- **scikit-learn**: classical ML algorithms and evaluation metrics
- **SentenceTransformers**: pre-trained sentence-level embeddings
- **Seaborn & Matplotlib**: visualization and plotting

### 🙌 Acknowledgements

- arXiv data via **Hugging Face Datasets**
- **SentenceTransformers** for multilingual and domain-agnostic embeddings

### 📌 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.


