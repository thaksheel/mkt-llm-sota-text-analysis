import pandas as pd
import asyncio, time
from openai import AsyncOpenAI
import os
from dotenv import load_dotenv
from prompts import Prompt, PromptStrategy, Responses
from typing import TypedDict, List, Dict
import re
import anthropic
from google import genai 
import google.generativeai as geminiai
from google.genai.types import HttpOptions


load_dotenv()


class Options(TypedDict):
    starttime = time.time()
    total_tokens_used: int = 0
    total_requests_used: int = 0
    lock = asyncio.Lock()


# TODO: Create a enum for all floating variables
p = time.time()
total_tokens_used = 0
total_requests_used = 0
lock = asyncio.Lock()


def estimate_tokens(prompt):
    # 1token ~ 4char and system prompt = 21 tokens
    return round(len(prompt) / 4, 0) + 21


async def fetch_async(
    client: AsyncOpenAI,
    prompt: str,
    model: str,
    estimated_tokens: int,
    count_request: int,
    options: dict,
) -> float:
    # TODO: find a way to avoid using globals
    global total_tokens_used
    global total_requests_used
    global lock
    block = False 
    async with lock:
        # TODO: update tokens and requests based using rates.xlsx
        if (
            total_tokens_used > options["TOKENS_PER_MIN"]
            or total_requests_used > options["REQUESTS_PER_MIN"]
        ):
            print(
                "Waiting for Token Limits",
                estimated_tokens,
                total_tokens_used,
                f"RunTime: {round((time.time()-p),4)}s",
            )
            total_tokens_used = 0
            total_requests_used = 0
            block = True
        else: 
            if total_requests_used%100 ==0: 
                print(f'{total_tokens_used} scheduled tokens | {total_requests_used} requested used')
            total_tokens_used += estimated_tokens
            total_requests_used += count_request
        if block:
            await asyncio.sleep(60)
    params = {
        "model": model,
        "temperature": 0.1,
        "seed": 123,
        "messages": [
            {
                "role": "system",
                "content": "You are an analytics tool that quantifies sentiment in textual data.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    }
    response = await client.chat.completions.create(**params) 
    print(f'rating complete | requests={total_requests_used} | tokens={total_tokens_used}')
    raw_output: str = response.choices[0].message.content
    try:
        rating = re.findall(r"\d+", raw_output)[-1]
    except ValueError:
        rating = float(-1)
        print(
            f"{model} returned non-digit as response. \nSee{response.choices[0].message.content} \nPrompt: {prompt}"
        )
    except IndexError: 
        rating = float(-2)
        print(
            f"{model} returned non-digit as response. \nSee{response.choices[0].message.content} \nPrompt: {prompt}"
        )
    return float(rating)


async def main(
    df: pd.DataFrame,
    models: List,
    strategies: List,
    client: AsyncOpenAI,
    options: Dict,
) -> pd.DataFrame: 
    clients = {
        'openai': AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY")), 
        'claude': anthropic.AsyncClient(api_key=os.getenv("CLAUDE_API_KEY")), 
        'gemini': genai.Client(http_options=HttpOptions(api_version="v1"), api_key=os.getenv("GEMINI_API_KEY")), 
    }
    print('started requests')
    for model in models:
        for strategy in strategies:
            for chain_of_thought in [False, True]:
                prompt_strat = PromptStrategy(
                    Prompt("", chain_of_thought=chain_of_thought, num_examples=10),
                    strategy=strategy,
                )
                tasks = []
                for _, row in df.iterrows():
                    review = row["ReviewText"]
                    prompt = prompt_strat.set_review(review).get_prompt()
                    tasks.append(
                        # TODO: should be asnycio.create_task instead 
                        asyncio.create_task(
                            fetch_async(
                                client,
                                prompt,
                                model,
                                estimate_tokens(prompt),
                                1,
                                options,
                            )
                        )
                    )
                results = await asyncio.gather(*tasks)
                cot = "cot-" if chain_of_thought else ""
                if "Bl0yiOsN" in model:
                    f = f"ft_gpt4.1_100-{strategy}-{cot}rating"
                elif "Bl1H4TNK" in model:
                    f = f"ft_gpt4.1_30-{strategy}-{cot}rating"
                elif "Bl1c9j5L" in model:
                    f = f"ft_gpt4.1_490-{strategy}-{cot}rating"
                else: 
                    f = f"{model}-{strategy}-{cot}rating"
                df[f] = [r for r in results]
        print(f"{model} done | Runtime: {round((time.time()-p)/60,4)}mins")
    return df


f = "./data/sr2000.csv"
f = "./data/sr77k.csv"
df = pd.read_csv(f)
df_P1 = df.dropna(
    subset=["ReviewText"], inplace=False, axis="index", ignore_index=False
)
# TODO: strange block in code when n=2000 but working with n=1000
df_P1 = df_P1.sample(n=1000, random_state=42)
df_P11 = df_P1[df_P1["ReviewText"] != "#NAME?"].copy()
openai_models_gpts = [
    # fine-tune models
    "ft:gpt-4.1-2025-04-14:lehigh-marketing-analytics:5-level-sentiment-analyzer0:Bl0yiOsN",  # 100
    "ft:gpt-4.1-2025-04-14:lehigh-marketing-analytics:5-level-sentiment-analyzer3:Bl1H4TNK",  # 30
    "ft:gpt-4.1-2025-04-14:lehigh-marketing-analytics:5-level-sentiment-analyzer1:Bl1c9j5L",  # 490
    # "gpt-3.5-turbo-0125",
    # "gpt-4.1",
    # "chatgpt-4o-latest",
    # "gpt-4o-2024-08-06",
]
options = {
    # TODO: create enum and use rates.xlsx to update those values
    "REQUESTS_PER_MIN": 5000 - 5,
    "TOKENS_PER_MIN": 45e4 - 300,
}
strategies = [
    "zero-shot",
    "few-shots",
]  # NOTE: do re-prompt later
async_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
df_P111 = df_P11.copy()
# NOTE: all loops must be in main to prevent event list closed error when blocked
df_P111 = asyncio.run(
    main(
        df_P111,
        models=openai_models_gpts,
        strategies=strategies,
        client=async_client,
        options=options,
    )
)
# NOTE: 2000sample took 70mins for 7 models
print(f"RunTime: {round((time.time()-p)/60,4)}mins")
df_P111.to_excel("./exports/openai_gpts_sr1000_2.xlsx", index=False)
