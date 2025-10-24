import random
from tqdm import tqdm
import json
import os
from typing import *
from ts_generator import (
    generate_controlled_attributes,
    generate_time_series,
    attribute_to_text,
)
from encoding_utils import timeseries_encoding
from attribute_utils import metric_to_controlled_attributes
import matplotlib.pyplot as plt
import numpy as np
import uuid
from typing import List, Dict, Any


STAGE = "TRAIN"
PLOT_TYPE = "PLOT1"
# CONFIG
ENCODING_METHOD = "z-score"
SEQ_LEN = 200  # Set to None for random seq_len
ANOMALY = True
MODE = "VLMSFT"  # DPO
if STAGE == "TRAIN":
    TOTAL_CNT = 5000
    OUTPUT_DATASET = f"./result/vit-zscore-fix.json"
    OUTPUT_LABEL = f"./labels/vit-zscore-fix.json"
    random.seed(42)
    np.random.seed(42)
else:
    TOTAL_CNT = 2000
    OUTPUT_DATASET = f"./result/vit-zscore-fix-eval.json"
    OUTPUT_LABEL = f"./labels/vit-zscore-fix-eval.json"
    random.seed(422)
    np.random.seed(422)
ANSWER_FORMAT = "intervals"

# All Config for TS Attributes (type & probability)
metric_config = json.load(open("./config/metric_set.json", "rt"))

def plot_time_series(
    ts: np.ndarray
) -> List[Dict[str, Any]]:
    """Plot time series and return a list of image dictionaries"""
    if PLOT_TYPE == "PLOT1":
        plt.figure(figsize=(12, 6))
        plt.plot(ts, label="Time Series", color="blue")
        plt.title("Time Series")
        plt.xlabel("Index")
        plt.ylabel("Value")
    else:
        raise Exception("Not Implemented")

    # Generate unique filename
    img_filename = f"ts_{uuid.uuid4().hex[:8]}.png"
    img_path = f"./SFT2_IMAGE_{PLOT_TYPE}/{img_filename}"
    # Save to local filesystem
    plt.savefig(f"./SFT2_IMAGE_{PLOT_TYPE}/{img_filename}", dpi=100, bbox_inches="tight")
    plt.close()

    return [img_path]


def univariate_seed_qa():
    if SEQ_LEN is None:
        current_seq_len = random.randint(64, 192)
    else:
        current_seq_len = SEQ_LEN

    # Randomly choose a type and metric name
    sample = random.choice(list(metric_config))
    category = sample["category"]
    metric = random.choice(sample["metrics"])

    position_start = []
    while len(position_start) < 3:
        num = random.randint(1, int(current_seq_len * 0.85))
        if all(
            [abs(num - existing) > current_seq_len / 8 for existing in position_start]
        ):
            position_start.append(num)

    # Choose a metric and generate
    attribute_set = metric_to_controlled_attributes(metric)
    attribute_set["change"]["position_start"] = position_start
    attribute_pool = generate_controlled_attributes(attribute_set)
    timeseries, attribute_pool = generate_time_series(attribute_pool, current_seq_len)

    attribute_pool["metric name"] = metric
    attribute_pool["anomaly"] = []

    # parse trend anomaly
    if len(attribute_pool["trend"]["trend_list"]) == 1:
        if attribute_pool["trend"]["trend_list"][0][0] == "keep steady":
            pass
        elif (
            attribute_pool["trend"]["trend_list"][0][0] == "increase"
            or attribute_pool["trend"]["trend_list"][0][0] == "decrease"
        ):
            attribute_pool["anomaly"].append(
                {
                    "index": (
                        attribute_pool["trend"]["trend_list"][0][1],
                        attribute_pool["trend"]["trend_list"][0][1] + 1,
                    ),
                    "description": f"there might be data anomalies because the metric {metric} continuously {str(attribute_pool['trend']['trend_list'][0][0])} from index {str(attribute_pool['trend']['trend_list'][0][1])}. Whether the business is anomalous needs to be judged based on metric and business information",
                    "level": "middle",
                }
            )
            pass
    else:
        for i in range(1, len(attribute_pool["trend"]["trend_list"])):
            attribute_pool["anomaly"].append(
                {
                    "index": (
                        attribute_pool["trend"]["trend_list"][i][1],
                        attribute_pool["trend"]["trend_list"][i][1] + 1,
                    ),
                    "description": f"there are data anomalies because the trend of the metric {metric} changes at index {attribute_pool['trend']['trend_list'][i][1]}",
                    "level": "high",
                }
            )
    # parse local anomaly
    if len(attribute_pool["local"]) != 0:
        for i in range(len(attribute_pool["local"])):
            attribute_pool["anomaly"].append(
                {
                    "index": (
                        attribute_pool["local"][i]["position_start"],
                        attribute_pool["local"][i]["position_end"],
                    ),
                    "description": f"there are data anomalies because the metric {metric} has {attribute_pool['local'][i]['type']} from index {str(attribute_pool['local'][i]['position_start'])} to index {str(attribute_pool['local'][i]['position_end'])}",
                    "level": "high",
                }
            )

    # Scalar
    if ENCODING_METHOD != None:
        scaled_timeseries, cur_ts_prompt, feature = timeseries_encoding(
            timeseries, ENCODING_METHOD
        )
        scaled_timeseries = [round(num, 3) for num in scaled_timeseries]
        instruction = f"You are a time series analysis expert. There is a metric called {metric} collected from {category}, mean of it is {feature['mean']}, standard deviation of it is {feature['std']}. After z-score standardization, the time series is: {str(list(scaled_timeseries))}. To get the original value, you need to use the following formula:\n\n$origin_x = x*std + mean$\n\n"
    else:
        scaled_timeseries = [round(num, 3) for num in timeseries]
        instruction = f"You are a time series analysis expert. This is a metric called {metric} collected from {category}: {str(list(scaled_timeseries))}. "

    # Generate QA
    questions, answers, fields, reject_answers, image_paths, anomaly_types = [], [], [], [], [], []
    
    questions.append(
        "<image>Given the time series visualization, analyze the time series."
    )
    answer = attribute_pool['seasonal']['detail'] + attribute_pool['trend']['detail'] +  attribute_pool['noise']['detail']
    for local in attribute_pool['local']:
        answer += local['detail']

    answers.append(
        answer
    )
    
    cur_fields = {"anomaly": "RESULT"}
    fields.append(cur_fields)
    image_path = plot_time_series(scaled_timeseries)[0]
    image_paths.append(image_path)


    # Generate final result
    result = []
    for q, a, p in zip(questions, answers, image_paths):
        result.append(
            {
                "instruction": instruction,
                "question": q,
                "answer": a,
                "image_path": p,
                "attribute_pool": [attribute_pool],
                "timeseries": [scaled_timeseries],
                "original_timeseries": [timeseries],
            }
        )

    return result

def multivariate_seed_qa():
    return []

def generate_seed_qa_dataset():
    generated_cnt = 0
    ts_idx = 0
    labels = []
    datas = []
    # Create output directory
    os.makedirs("result", exist_ok=True)
    os.makedirs("labels", exist_ok=True)

    with tqdm(total=TOTAL_CNT, desc="Generating seed qa") as t, open(
        OUTPUT_DATASET, "wt"
    ) as f:
        while True:
            # Generate seed qa
            try:
                if random.random() > -1:
                    seed_qa = univariate_seed_qa()
                else:
                    seed_qa = multivariate_seed_qa()
            except Exception as err:
                print(err)
                # Error when generating random time series, just try again
                continue

            # Process seed qa
            for item in seed_qa:
                cur_label = {
                }
                if MODE == "SFT":
                    cur_data = {
                        "instruction": item["instruction"] + item["question"],
                        "input": "",
                        "output": item["answer"],
                        # 'timeseries': timeseries_to_list(item['timeseries'])
                    }
                elif MODE == "VLMSFT":
                    cur_data = {
                        "messages": [
                            {
                                "role": "user",
                                "content": item["question"],
                            },
                            {
                                "role": "assistant", "content": item["answer"]
                            },
                        ],
                        "images": item["image_path"],
                    }
                else:
                    cur_data = {
                        "conversations": [
                            {
                                "from": "human",
                                "value": item["instruction"] + item["question"],
                            }
                        ],
                        "chosen": {"from": "gpt", "value": item["answer"]},
                        "rejected": {"from": "gpt", "value": item["reject_answer"]},
                    }

                labels.append(cur_label)
                datas.append(cur_data)
                generated_cnt += 1
                t.update()
            ts_idx += 1

            if generated_cnt >= TOTAL_CNT:
                break
    json.dump(labels, open(OUTPUT_LABEL, "wt"), ensure_ascii=False, indent=4)
    json.dump(datas, open(OUTPUT_DATASET, "wt"), ensure_ascii=False, indent=4)

    print(
        f"Finished! Total {generated_cnt} samples generated. Saved to {OUTPUT_DATASET} and {OUTPUT_LABEL}."
    )


if __name__ == "__main__":
    generate_seed_qa_dataset()