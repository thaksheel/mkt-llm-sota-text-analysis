import copy
import json
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Literal, Optional, List, Dict 

def evaluate_models(
    df: pd.DataFrame,
    start_col: str,
    rating_col: str,
    end_col: str = None, 
) -> pd.DataFrame:
    """
    Computes the accuracy, f1-score of

    Parameters
    ----------
    df : pd.DataFrame
        data with llms models ratings
    start_col : str
        first column with the llm model ratings
    rating_col : str
        column with ground truth

    Returns
    -------
    pd.DataFrame
        df with models evaluations scores against ground truth
    """
    if end_col: 
        experiments = df.loc[:, start_col:end_col]
    else: 
        experiments = df.loc[:, start_col:]
    ground_truth = df.loc[:, rating_col]
    scores = {
        "model-prompt": [],
        "accuracy": [],
        "f1-score": [],
        "recall": [],
        "precision": [],
    }
    for col in experiments.columns.tolist():
        d = [float(i) for i in experiments[col]]
        scores["model-prompt"].append(col)
        scores["accuracy"].append(accuracy_score(ground_truth, d))
        scores["recall"].append(recall_score(ground_truth, d, average="weighted"))
        scores["precision"].append(precision_score(ground_truth, d, average="weighted"))
        scores["f1-score"].append(f1_score(ground_truth, d, average="weighted"))
    return pd.DataFrame(scores)


def write_finetune_data(
    df: pd.DataFrame,
    fileout: str,
) -> list:
    """
    Creates finetune jsonl dataset for openai gpt models from full length of df.

    Parameters
    ----------
    df : pd.DataFrame
        data with "ReviewText" and "Rating" columns must be present
    fileout : str
        output file name

    Returns
    -------
    list
        list type containing the jsonl data
    """
    jsonl_template = {
        "messages": [
            {
                "role": "system",
                "content": "You are an analytics tool that quantifies sentiment in textual data",
            },
            {"role": "user", "content": "prompt"},
            {
                "role": "assistant",
                "content": "ground truth",
            },
        ]
    }
    data = []
    for _, row in df.iterrows():
        d = copy.deepcopy(jsonl_template)
        prompt = f"""Given this product review from a customer, what is the sentiment conveyed? Rate it from 1, 2, 3, 4, 5 where 1 is negative and 5 is positive? 
    Product Review: {row['ReviewText']}
    Return only the rating as a number, nothing else. The rating is """
        d["messages"][1]["content"] = prompt
        d["messages"][2]["content"] = str(row["Rating"])
        data.append(d)
    with open(fileout, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    return data


def clean_finetune_data(df: pd.DataFrame) -> pd.DataFrame:
    df["ReviewText"] = df["ReviewText"].astype(str)
    df["textchar"] = df["ReviewText"].apply(len)
    df = df[
        (df["textchar"] >= df["textchar"].quantile(0.25))
        & (df["textchar"] <= df["textchar"].quantile(0.75))
    ]
    lengths = [len(df[df["Rating"] == i]) for i in range(1, 6)]
    return pd.concat(
        [
            group.sample(n=min(lengths), random_state=42)
            for _, group in df.groupby("Rating")
        ],
        ignore_index=True,
    )

def create_class(level: Literal["binary", "3-level"]):
    '''Use with the .apply() method on a df. For instance, df[Rating].apply(create_class(binary))'''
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

if __name__ == "__main__":
    # df = pd.read_csv("./data/sr77k.csv")
    # df_P1 = df.dropna(
    #     subset=["ReviewText"], inplace=False, axis="index", ignore_index=False
    # )
    # df_P11 = df_P1[df_P1["ReviewText"] != "#NAME?"].copy()
    # df_P111 = df_P11.sample(n=76000, random_state=42) 
    # df_P111 = clean_finetune_data(df_P111)
    # for n in [12, 25, 50, 100, 200, 400, 800]:
    #     fileout = f"./exports/ft/ft-sr-{n}.jsonl"
    #     jsonl_data = write_finetune_data(df_P111.sample(n=n, random_state=42), fileout)
    #     print(len(jsonl_data)) 

    df = pd.read_excel('./exports/openai_gpts_sr1000_0.xlsx') 
    start_col = 'gpt-4.1-zero-shot-rating' 
    end_col = 'ft_gpt4.1_490-few-shots-cot-rating' 
    df_P1 = df.loc[:,start_col:end_col].copy()
    for level in ['3-level', 'binary']: 
        for col in df.loc[:,start_col:end_col].columns: 
            f = f'{col}_{level}' 
            df_P1[f] = df_P1[col].apply(create_class(level)) 
    
    for level in ['3-level', 'binary']: 
        start_col = f'gpt-4.1-zero-shot-rating_{level}' 
        end_col = f'ft_gpt4.1_490-few-shots-cot-rating_{level}' 
        df_P1[level] = df['Rating'].apply(create_class(level)) 
        if level == 'binary': 
            df_P1.dropna(inplace=True)
        scores = evaluate_models(df_P1, start_col=start_col, end_col=end_col, rating_col=level)
        print(scores)
        f = f"./exports/scores/openai_scores_{level}.xlsx"
        scores.to_excel(f, index=False)
    # df_P1.to_excel('./exports/scores/openai_gpts_sr1000_levels0.xlsx', index=False)
    # print(df_P1)
