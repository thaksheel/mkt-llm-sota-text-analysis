import pandas as pd
import re
import time
from scipy.sparse import hstack
from typing import Literal, Optional, List
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    RepeatedStratifiedKFold,
    train_test_split,
)
from sklearn.feature_extraction.text import CountVectorizer
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from scipy.stats import ttest_rel
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor

import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class SentimentClassifier:
    def __init__(
        self,
        filename: str,
        review_col: str,
        groundtruth: str,
        class_levels: List = ["Rating", "3-level", "binary"],
        methods: List = ["rf", "nn", "svm"],
    ):
        self.df = pd.read_csv(filename)
        self.review_col = review_col
        self.groundtruth = groundtruth
        self.class_levels = class_levels
        self.methods = methods
        self.df_P1 = None
        self.df_dtm = None

    def quick_clean(self, sample_size):
        df_P1 = self.df.dropna(
            subset=[self.review_col], inplace=False, axis="index", ignore_index=False
        )
        df_P1 = df_P1[df_P1[self.review_col] != "#NAME?"].copy()
        df_P1["row_id"] = df_P1.index
        df_P1 = df_P1.sample(n=sample_size, random_state=41)
        self.df_P1: pd.DataFrame = df_P1.reset_index(inplace=False).copy()
        return self

    def filter_useful(self, cols: List):
        return self.df_P1.loc[:, cols].copy()

    @classmethod
    def clean_text(cls, mode: str = Literal["unigram", "bigram"]):
        def _clean_text(text: str, mode: str = Literal["unigram", "bigram"]):
            text = text.lower()  # Case normalization
            text = re.sub(r"\d+", "", text)  # Remove numbers
            text = re.sub(r"[^\w\s]", "", text)  # Remove punctuation
            text = re.sub(r"\s+", " ", text).strip()  # Remove extra whitespace
            tokens = word_tokenize(text)
            if mode == "unigram":
                tokens = [t for t in tokens if 3 <= len(t) <= 20]
            elif mode == "bigram":
                tokens = [t for t in tokens if 6 <= len(t) <= 20]
            stemmer = PorterStemmer()
            stems = [stemmer.stem(token) for token in tokens]
            return stems

        return lambda text: _clean_text(text, mode=mode)

    def pre_process_data(
        self, documents: pd.DataFrame, min_df_uni: int = 4, min_df_bi: int = 7
    ) -> pd.DataFrame:
        # 1) Create Unigram DTM
        unigram_vectorizer = CountVectorizer(
            ngram_range=(1, 1),
            min_df=min_df_uni,  # min_uni = 4
            binary=True,
            stop_words="english",
            lowercase=False,
            tokenizer=self.clean_text("unigram"),
        )
        dtm_unigram = unigram_vectorizer.fit_transform(documents[self.review_col])
        # 2) Create Bigram DTM
        bigram_vectorizer = CountVectorizer(
            ngram_range=(2, 2),
            min_df=min_df_bi,  # min_bi = 7
            binary=True,
            stop_words="english",
            lowercase=False,
            tokenizer=self.clean_text("bigram"),
        )
        dtm_bigram = bigram_vectorizer.fit_transform(documents[self.review_col])
        # 3) Combine DTMs
        combined_dtm = hstack([dtm_unigram, dtm_bigram])
        feature_names = list(unigram_vectorizer.get_feature_names_out()) + list(
            bigram_vectorizer.get_feature_names_out()
        )
        dtm_df = pd.DataFrame(combined_dtm.toarray(), columns=feature_names)
        self.df_dtm: pd.DataFrame = pd.merge(
            documents, dtm_df, left_index=True, right_index=True, how="inner"
        )
        return self.df_dtm

    def create_class(self, level: Literal["binary", "3-level"]):
        def _create_class(
            rating: float, level: Literal["binary", "3-level"]
        ) -> Optional[int]:
            rating = int(rating)
            if level == "binary":
                if rating == 3:
                    return None  # neutral
                elif rating < 3:
                    return -1  # negative
                else:
                    return 1  # positive
            elif level == "3-level":
                if rating == 3:
                    return 0  # neutral
                elif rating < 3:
                    return -1  # negative
                else:
                    return 1  # positive

        return lambda rating: _create_class(rating, level)

    # def grid_search(self, model, X, y, ):

    def select_model(self, X, y, model: str = Literal["rf", "svm", "nn"]):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        if model == "rf":
            # Calculate the range for max_features
            total_features = X_train.shape[1]
            sqrt_features = int(total_features**0.5)
            max_features_range = [sqrt_features, sqrt_features * 2]
            param_grid = {
                "max_features": max_features_range,
                "n_estimators": [100],
                "criterion": ["gini"],  # Keep criterion fixed
            }
            model = RandomForestClassifier(random_state=42)
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring="accuracy",
                cv=5,  # 5-fold cross-validation
                n_jobs=-1,  # Use all available cores
                verbose=0,
            )
            grid_search.fit(X_train, y_train)
            return RandomForestClassifier(
                random_state=42,
                criterion=grid_search.best_params_["criterion"],
                n_estimators=grid_search.best_params_["n_estimators"],
                max_features=grid_search.best_params_["max_features"],
            )
        elif model == "svm":
            param_grid = {
                "C": [0.01, 0.1, 1, 10, 100],
            }
            model = SVC(kernel="linear", random_state=42)
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring="accuracy",
                cv=5,  # 5-fold cross-validation
                n_jobs=-1,  # Use all available cores
                verbose=0,
            )
            grid_search.fit(X_train, y_train)
            return SVC(
                kernel="linear", C=grid_search.best_params_["C"], random_state=42
            )
        elif model == "nn":
            param_grid = {
                "hidden_layer_sizes": [1, 2, 4, 8, 16, 32],
            }
            model = MLPClassifier(
                # hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=500,
                random_state=42,
            )
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring="accuracy",
                cv=5,  # 5-fold cross-validation
                n_jobs=-1,  # Use all available cores
                verbose=0,
            )
            grid_search.fit(X_train, y_train)
            return MLPClassifier(
                hidden_layer_sizes=(
                    grid_search.best_params_["hidden_layer_sizes"]
                ), 
                activation="relu",  # Activation function
                solver="adam",  # Optimizer
                max_iter=500,  # Number of training iterations
                random_state=42,
            )
        else:
            return None

    def classify_sentiment(self, df_o: pd.DataFrame, n_splits: int, n_repeats: int):
        model_accuracies = {}
        for method in self.methods:
            for target in self.class_levels:
                df = df_o.copy()
                if target != "Rating":
                    df[target] = df[self.groundtruth].apply(self.create_class(target))
                if target == "binary":
                    df.dropna(inplace=True)
                X = df.drop(
                    columns=["index", self.groundtruth, target, self.review_col],
                    errors="ignore",
                ).copy()
                y = df[target].copy()
                cv_strategy = RepeatedStratifiedKFold(
                    n_splits=n_splits, n_repeats=n_repeats, random_state=42
                )
                results = cross_val_score(
                    self.select_model(method), X, y, cv=cv_strategy, scoring="accuracy"
                )
                f = f"{method}_{target}"
                model_accuracies[f] = results
                print(f, "done")
        return pd.DataFrame(model_accuracies)

    def classify_sentiment_parallel(
        self, df_o: pd.DataFrame, n_splits: int, n_repeats: int
    ):
        model_accuracies = {}

        # Helper function to run a single (method, target) pair
        def run_model(method, target):
            df = df_o.copy()
            if target != "Rating":
                df[target] = df[self.groundtruth].apply(self.create_class(target))
            if target == "binary":
                df.dropna(inplace=True)
            X = df.drop(
                columns=["index", self.groundtruth, target, self.review_col],
                errors="ignore",
            ).copy()
            y = df[target].copy()
            cv_strategy = RepeatedStratifiedKFold(
                n_splits=n_splits, n_repeats=n_repeats, random_state=42
            )
            results = cross_val_score(
                self.select_model(method), X, y, cv=cv_strategy, scoring="accuracy"
            )
            key = f"{method}_{target}"
            print(f"{key} done")
            return key, results

        # Multithread the model runs
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(run_model, method, target)
                for method in self.methods
                for target in self.class_levels
            ]
            for future in as_completed(futures):
                key, results = future.result()
                model_accuracies[key] = results
        return pd.DataFrame(model_accuracies)

    def liwc_sentiment(
        self,
        filename: str,
        sample_size: int,
        n_splits: int,
        n_repeats: int,
    ) -> pd.DataFrame:
        lwic_data = pd.read_csv(filename)
        lwic_data.dropna(inplace=True)
        df = lwic_data.sample(n=sample_size, random_state=42)
        df["emo_comp"] = df["emo_pos"] - df["emo_neg"]
        df["tone_comp"] = df["tone_pos"] - df["tone_neg"]
        df_short = df[
            [
                "Rating",
                "Affect",
                "emotion",
                "Tone",
                "Exclam",
                "conflict",
                "emo_comp",
                "tone_comp",
            ]
        ].copy()
        return self.classify_sentiment(df_short, n_splits, n_repeats)

    def paired_ttest(self, df: pd.DataFrame):
        data = {}
        for level in self.class_levels:
            data[level] = self.methods
            fields = [f"{method}_{level}" for method in self.methods]
            for f1 in fields:
                data[f1] = []
                for f2 in fields:
                    data[f1].append(ttest_rel(df[f1], df[f2])[1])
        return pd.DataFrame(data)


if __name__ == "__main__":
    sr_filename = "./data/sr77k.csv"
    liwc_filename = "./data/sr_liwc_50k.csv"
    p = time.time()
    class_levels = ["Rating", "3-level", "binary"]
    methods = ["rf", "nn"]
    methods = ["rf", "nn", "svm"]
    sc = SentimentClassifier(sr_filename, "ReviewText", "Rating", class_levels, methods)
    # ttest_table = sc.paired_ttest(
    #     pd.read_excel("./exports/sentiment_class_results0.xlsx")
    # )
    # ttest_table.to_excel("./exports/ttest_results1.xlsx", index=False)
    # results = sc.liwc_sentiment(liwc_filename, 5000, 10, 5)
    # results.to_excel('./exports/sentiment_class_results0.xlsx', index=False)
    cols = ["row_id", "Rating", "ReviewText"]
    df_sr_fliter = sc.quick_clean(sample_size=5000).filter_useful(cols)
    df_dtm = sc.pre_process_data(df_sr_fliter)
    df_results = sc.classify_sentiment_parallel(df_dtm, 10, 5)
    df_results.to_excel("./exports/sc_dtm_results5000_1.xlsx", index=False)

    ttest_table = sc.paired_ttest(df_results)
    ttest_table.to_excel("./exports/ttest_results_dtm1.xlsx", index=False)

    # NOTE: took 1hr for 5000 samples, svm runs slowly
    print(f"RunTime={round((time.time()-p)/60, 2)}mins")
    # print(results)
    # print(ttest_table)
    print(df_results)
