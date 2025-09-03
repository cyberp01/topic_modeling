from typing import List

import numpy as np

from data.load_dataset import load_arxiv_dataset
from preprocessing.preprocess import preprocess_samples
from utils.label_mapping import build_label_mappings

from vectorizers.bag_of_words import BagOfWordsVectorizer
from vectorizers.tfidf import TfidfTextVectorizer
from vectorizers.embedding import EmbeddingTextVectorizer

from models.kmeans import train_and_test_kmeans
from models.knn import train_and_test_knn
from models.decision_tree import train_and_test_decision_tree
from models.naive_bayes import train_and_test_naive_bayes

from evaluation.plot_confusion import plot_confusion_matrix

# stratified split
from sklearn.model_selection import train_test_split

import warnings

warnings.filterwarnings("ignore")

def main() -> None:
    categories_to_select = ["astro-ph", "cond-mat", "cs", "math", "physics"]

    raw_samples = load_arxiv_dataset(categories_to_select, max_samples=1000, split="train")
    preprocessed_samples = preprocess_samples(raw_samples)

    texts: List[str] = [s["text"] for s in preprocessed_samples]
    labels: List[str] = [s["label"] for s in preprocessed_samples]

    label_to_id, id_to_label = build_label_mappings(labels)
    y_full = [label_to_id[label] for label in labels]

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, y_full, test_size=0.2, random_state=42, stratify=y_full
    )

    # Vectorizers
    bow_vectorizer = BagOfWordsVectorizer()
    tfidf_vectorizer = TfidfTextVectorizer()
    embedding_vectorizer = EmbeddingTextVectorizer()

    X_train_bow = bow_vectorizer.fit_transform(X_train_texts)
    X_test_bow = bow_vectorizer.transform(X_test_texts)

    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_texts)
    X_test_tfidf = tfidf_vectorizer.transform(X_test_texts)

    X_train_embeddings = embedding_vectorizer.fit_transform(X_train_texts)
    X_test_embeddings = embedding_vectorizer.transform(X_test_texts)

    sorted_labels = [id_to_label[i] for i in range(len(id_to_label))]

    # KMeans
    km_bow_labels, km_bow_accuracy, _ = train_and_test_kmeans(
        X_train_bow, y_train, X_test_bow, y_test, id_to_label, n_clusters=len(label_to_id)
    )
    km_tfidf_labels, km_tfidf_accuracy, _ = train_and_test_kmeans(
        X_train_tfidf,
        y_train,
        X_test_tfidf,
        y_test,
        id_to_label,
        n_clusters=len(label_to_id),
    )
    km_embeddings_labels, km_embeddings_accuracy, _ = train_and_test_kmeans(
        X_train_embeddings,
        y_train,
        X_test_embeddings,
        y_test,
        id_to_label,
        n_clusters=len(label_to_id),
    )

    print("Accuracies for K-Means:")
    print(f"Bag of Words: {km_bow_accuracy:.4f}")
    print(f"TF-IDF: {km_tfidf_accuracy:.4f}")
    print(f"Embeddings: {km_embeddings_accuracy:.4f}")

    plot_confusion_matrix(y_test, km_bow_labels, sorted_labels, "KMeans Confusion Matrix (Bag of Words)")
    plot_confusion_matrix(y_test, km_tfidf_labels, sorted_labels, "KMeans Confusion Matrix (TF-IDF)")
    plot_confusion_matrix(y_test, km_embeddings_labels, sorted_labels, "KMeans Confusion Matrix (Embeddings)")

    # KNN
    knn_bow_labels, knn_bow_accuracy, _ = train_and_test_knn(
        X_train_bow, y_train, X_test_bow, y_test, sorted_labels
    )
    knn_tfidf_labels, knn_tfidf_accuracy, _ = train_and_test_knn(
        X_train_tfidf, y_train, X_test_tfidf, y_test, sorted_labels
    )
    knn_embeddings_labels, knn_embeddings_accuracy, _ = train_and_test_knn(
        X_train_embeddings, y_train, X_test_embeddings, y_test, sorted_labels
    )

    print("Accuracies for KNN:")
    print(f"Bag of Words: {knn_bow_accuracy:.4f}")
    print(f"TF-IDF: {knn_tfidf_accuracy:.4f}")
    print(f"Embeddings: {knn_embeddings_accuracy:.4f}")

    plot_confusion_matrix(
        y_test, knn_bow_labels, sorted_labels, "KNN Confusion Matrix (Bag of Words)", "pdf/Figures/knn_bow_confusion_matrix.pdf"
    )
    plot_confusion_matrix(
        y_test, knn_tfidf_labels, sorted_labels, "KNN Confusion Matrix (TF-IDF)", "pdf/Figures/knn_tfidf_confusion_matrix.pdf"
    )
    plot_confusion_matrix(
        y_test, knn_embeddings_labels, sorted_labels, "KNN Confusion Matrix (Embeddings)", "pdf/Figures/knn_embeddings_confusion_matrix.pdf"
    )

    # Decision Tree
    dt_bow_labels, dt_bow_accuracy, _ = train_and_test_decision_tree(
        X_train_bow, y_train, X_test_bow, y_test, sorted_labels
    )
    dt_tfidf_labels, dt_tfidf_accuracy, _ = train_and_test_decision_tree(
        X_train_tfidf, y_train, X_test_tfidf, y_test, sorted_labels
    )
    dt_embeddings_labels, dt_embeddings_accuracy, _ = train_and_test_decision_tree(
        X_train_embeddings, y_train, X_test_embeddings, y_test, sorted_labels
    )

    print("Accuracies for Decision Tree:")
    print(f"Bag of Words: {dt_bow_accuracy:.4f}")
    print(f"TF-IDF: {dt_tfidf_accuracy:.4f}")
    print(f"Embeddings: {dt_embeddings_accuracy:.4f}")

    # Naive Bayes
    from models.naive_bayes import train_and_test_naive_bayes

    nb_bow_labels, nb_bow_accuracy, _ = train_and_test_naive_bayes(
        X_train_bow, y_train, X_test_bow, y_test, sorted_labels
    )
    nb_tfidf_labels, nb_tfidf_accuracy, _ = train_and_test_naive_bayes(
        X_train_tfidf, y_train, X_test_tfidf, y_test, sorted_labels
    )
    nb_embeddings_labels, nb_embeddings_accuracy, _ = train_and_test_naive_bayes(
        X_train_embeddings, y_train, X_test_embeddings, y_test, sorted_labels
    )

    print("Accuracies for Naive Bayes:")
    print(f"Bag of Words: {nb_bow_accuracy:.4f}")
    print(f"TF-IDF: {nb_tfidf_accuracy:.4f}")
    print(f"Embeddings: {nb_embeddings_accuracy:.4f}")


if __name__ == "__main__":
    main()


