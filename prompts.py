import pandas as pd
from dataclasses import dataclass
from typing import TypedDict, Literal, Optional
from enum import Enum

import torch
from sklearn.neighbors import NearestNeighbors
import numpy as np

import warnings

warnings.filterwarnings("ignore")


class Methods(Enum):
    ZERO_SHOT = 0
    ZERO_SHOT_COT = 1
    FEW_SHOT = 2
    FEW_SHORT_COT = 3


class ClassLevels(Enum):
    BINARY = "-1 to 1 where -1 is negative sentiment and 1 is positive sentiment"
    THREE_LEVELS = "-1, 0, 1 where -1 is negative sentiments, 0 is neutral sentiments, and 1 is positive sentiments"
    FIVE_LEVELS = (
        "1, 2, 3, 4, 5 where 1 is negative sentiments and 5 is positive sentiments"
    )


class RatingReasoning(Enum):
    RATING = "Return only the rating as a number, nothing else. \nRating: "
    REASONING = (
        "Return the response in the following format. \n\nRating: \n\nReasoning "
    )


class ShotsExamples:
    """Using random selections of demonstration through the df while removing test review"""

    def __init__(
        self,
        df: pd.DataFrame,
        review: str,
        review_col: str = "ReviewText",
        rating_col: str = "Rating",
    ):
        self.review_col = review_col
        self.rating_col = rating_col
        self.df = df[df[review_col] != review]
        self.examples = []

    def get_examples(self, amount: int) -> list:
        df_rand = self.df.sample(frac=1).reset_index(
            drop=True, inplace=False
        )
        self.examples = [
            (f"Rating: {row[self.rating_col]}", f"Review: {row[self.review_col]}")
            for _, row in df_rand.iterrows()
        ]
        return self.examples[:amount]


class KATEShotsExamples:
    """Using KATE with RoBERTa pretraiend on SST2 and kNN to select nearest neighbor of given review in entire dataset"""

    def __init__(
        self,
        df: pd.DataFrame,
        review: str,
        embeddings: Optional[np.ndarray] = None,
        encoder_name: str = "philschmid/roberta-large-sst2",
        cache_dir: str = "/Research/huggingface/transformers/cached",
        review_col: str = "ReviewText",
        rating_col: str = "Rating",
    ):

        self.review_col = review_col
        self.rating_col = rating_col
        self.review = review
        # self.df = df[df[review_col] != review]
        self.df = df
        self.df.reset_index(inplace=True, drop=True)

        if embeddings is None:
            print("loading roberta sst2")
            from transformers import RobertaTokenizer, RobertaModel

            self.tokenizer = RobertaTokenizer.from_pretrained(
                encoder_name, cache_dir=cache_dir
            )
            self.model = RobertaModel.from_pretrained(encoder_name, cache_dir=cache_dir)
            self.model.eval()
            print("processing embeddings")
            self.df["embeddings"] = self.df[review_col].apply(self.get_review_embedding)
            self.embeddings = np.stack(self.df["embeddings"].values)
        elif embeddings is not None:
            self.embeddings = embeddings
            # self.df["embeddings"] = embeddings

    def get_review_embedding(self, text) -> np.ndarray:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding=True, max_length=512
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        # TODO: Use the [CLS] token representation (first token) as the sentence embedding
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.squeeze().numpy()

    def get_examples(self, num_examples: int, review: Optional[str] = None):
        if review is None:
            review = self.review
        if self.embeddings is None and self.model is not None:
            review = self.get_review_embedding(review).reshape(1, -1)
        elif self.embeddings is not None:
            review = self.df[self.df[self.review_col] == review]["embeddings"].values
            review = np.array(review[0]).reshape(1, -1)
        nbrs = NearestNeighbors(
            n_neighbors=num_examples + 1, algorithm="ball_tree", n_jobs=-1
        ).fit(self.embeddings)
        distances, indices = nbrs.kneighbors(review)
        few_shots = [
            (self.df.loc[i, self.review_col], int(self.df.loc[i, self.rating_col]))
            for k, i in enumerate(indices[0])
            if distances[0][k] > 0
        ]
        self.examples = [(f"Rating: {f[1]}", f"Review: {f[0]}") for f in few_shots]
        return self.examples[:num_examples]

    def get_embeddings(self):
        return self.embeddings


class Responses(TypedDict):
    rating: int
    reasoning: str


@dataclass
class Prompt:
    review: str
    chain_of_thought: bool = False
    rreasoning: RatingReasoning = RatingReasoning.RATING
    class_level: ClassLevels = ClassLevels.FIVE_LEVELS
    num_examples: int = 10


class PromptStrategy:
    def __init__(
        self,
        prompt: Prompt,
        strategy: Literal["zero-shot", "few-shots", "re-prompt"],
        df: pd.DataFrame,
        few_shots_type: Literal["random", "kate"],
        responses: Optional[set[Responses]] = None,
        embeddings: Optional[np.ndarray] = None,
    ):
        self.prompt = prompt
        self.responses = responses
        self.strategy = strategy
        if embeddings is not None:
            assert (
                embeddings.shape[0] == df.shape[0]
            ), "samples in embeddings and df must match"
        self.embeddings = embeddings
        self.few_shots_type = few_shots_type
        self.df = df

    def set_review(self, review):
        self.prompt.review = review
        return self

    def zero_shot(self) -> str:
        if self.prompt.chain_of_thought:
            cot = "Let's work this out in a step by step way to sure we have the right answer."
        else:
            cot = ""
        s = f"""Given this product review from a customer, what is the sentiment conveyed? Rate it from {self.prompt.class_level.value}? \nReview: {self.prompt.review} \n{cot} \n{self.prompt.rreasoning.value}"""
        return s

    def few_shots(self) -> str:
        if self.prompt.chain_of_thought:
            cot = "Let's work this out in a step by step way to sure we have the right answer."
        else:
            cot = ""
        examples_str = ""
        if self.few_shots_type == "random":
            shots = ShotsExamples(self.df, self.prompt.review)
            rand_shots = shots.get_examples(self.prompt.num_examples)
            for l in rand_shots:
                examples_str += f"{l[1]} \n{l[0]} \n"
        elif self.few_shots_type == "kate":
            if self.embeddings is not None:
                embeddings = self.embeddings
            else:
                embeddings = None
            kate = KATEShotsExamples(self.df, self.prompt.review, embeddings=embeddings)
            self.embeddings = kate.get_embeddings()
            for l in kate.get_examples(self.prompt.num_examples):
                examples_str += f"{l[1]} \n{l[0]} \n"
        s = f"""Given this product review from a customer, what is the sentiment conveyed? Rate it from {self.prompt.class_level.value}.\n{examples_str} \n{cot} \nReview: {self.prompt.review} \n{self.prompt.rreasoning.value}"""
        return s

    def re_prompt(self) -> str:
        res = ""
        for i, z in enumerate(self.responses):
            res += (
                f"assistant{i+1} rating={z['rating']} reasoning is {z['reasoning']}, \n"
            )
        ins = f"""Given this product review from a customer, what is the sentiment conveyed? Rate it from {self.prompt.class_level.value}? 
        Product Review: {self.prompt.review}"""
        s = f"""You are a marketing sentiment analysis manager. Several sentiment analysis assistants gave were given the following instruction: {ins}. The assistants ratings are different. Consider each of their reasoning and select the rating that matches the product review. 
        Assistants reasoning: 
            {res}
        Return only the rating as a number, nothing else. The final rating is"""
        return s

    def get_prompt(
        self,
    ) -> Optional[str]:
        if self.strategy == "zero-shot":
            return self.zero_shot()
        elif self.strategy == "few-shots":
            return self.few_shots()
        elif self.strategy == "re-prompt":
            return self.re_prompt()
        else:
            return None


if __name__ == "__main__":
    prompt = Prompt("this is a test review", chain_of_thought=True, num_examples=3)
    # TODO: method for selecting results to re-prompt on. Have this in ipynb but not consolidated here
    r = [
        Responses({"rating": 4, "reasoning": "test0"}),
        Responses({"rating": 2, "reasoning": "test1"}),
        Responses({"rating": 3, "reasoning": "test2"}),
    ]
    f = "./data/sr2000.csv"
    df = pd.read_csv(f)
    df_P1 = df.dropna(
        subset=["ReviewText"], inplace=False, axis="index", ignore_index=False
    )
    df_P11 = df_P1[df_P1["ReviewText"] != "#NAME?"].copy()
    df_P11 = df_P11.sample(n=20, random_state=41).reset_index(drop=True)
    prompt_strat = PromptStrategy(
        prompt, strategy="few-shots", df=df_P11, few_shots_type="kate"
    )
    r = prompt_strat.set_review(df_P11.loc[3, "ReviewText"]).get_prompt()
    print(r)
    r = prompt_strat.set_review(df_P11.loc[1, "ReviewText"]).get_prompt()
    print(r)
    r = prompt_strat.set_review(df_P11.loc[10, "ReviewText"]).get_prompt()
    print(r)

    # print(prompt_strategy_reprompt.get_prompt(strategy="re-prompt"))
    # # print(prompt_strategy_zeroshot.get_prompt(strategy="zero-shot"))
    # print(prompt_strategy_fewshots.get_prompt(strategy="few-shots"))
