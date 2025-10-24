import os
import sys
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
from PIL import Image
import matplotlib.pyplot as plt
import re
import io
import base64
import argparse
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2ForCausalLM
from qwen_vl_utils import process_vision_info
from vus.metrics import get_metrics
from sklearn.preprocessing import MinMaxScaler
import math
from tqdm import tqdm

ONE_SHOT = False
FEW_SHOT = False
COT = True

def extract_boxed_content(text: str) -> Union[str, None]:
    """从文本中提取最后一个 \boxed{} 中的内容"""
    try:
        pattern = r"\\boxed\{(.*?)\}"
        matches = list(re.finditer(pattern, text, re.DOTALL))
        if matches:
            # 获取最后一个匹配项
            last_match = matches[-1]
            return last_match.group(1)
        else:
            return None
    except:
        return None


def extract_anomaly_intervals(text: str) -> Union[List[List[int]], None]:
    """从 \boxed{} 标签中提取异常区间"""
    content = extract_boxed_content(text)
    if not content:
        return None
    try:
        intervals = eval(content)
        if not isinstance(intervals, list):
            return None

        processed_intervals = []
        for x in intervals:
            if not isinstance(x, list):
                return None

            # 处理单点情况
            if len(x) == 1:
                if isinstance(x[0], (int, float)):
                    processed_intervals.append([int(x[0]), int(x[0])])
            # 处理区间情况
            elif len(x) == 2:
                if (
                    isinstance(x[0], (int, float))
                    and isinstance(x[1], (int, float))
                    and x[0] <= x[1]
                ):
                    processed_intervals.append([int(x[0]), int(x[1])])
            else:
                return None

        # 确保区间是有序的
        processed_intervals.sort(key=lambda x: x[0])
        return processed_intervals
    except:
        return None


def merge_overlapping_intervals(intervals: List[List[int]]) -> List[List[int]]:
    """
    合并重叠的区间
    
    Args:
        intervals: 区间列表 [[start1, end1], [start2, end2], ...]
        
    Returns:
        合并后的区间列表
    """
    if not intervals:
        return []
    
    # 确保区间格式正确并排序
    processed_intervals = []
    for start, end in intervals:
        if start > end:
            start, end = end, start
        processed_intervals.append([start, end])
    
    processed_intervals.sort(key=lambda x: x[0])
    
    merged = [processed_intervals[0]]
    
    for current in processed_intervals[1:]:
        last = merged[-1]
        # 如果当前区间与最后一个区间重叠或相邻
        if current[0] <= last[1] + 1:  # +1 允许相邻区间合并
            # 合并区间
            merged[-1] = [last[0], max(last[1], current[1])]
        else:
            merged.append(current)
    
    return merged


def point_adjust_f1(
    pred_intervals: List[List[int]], gt_intervals: List[List[int]], ts_length: int
) -> Tuple[float, float, float, int, int, int]:
    """
    计算point-adjust F1分数

    Args:
        pred_intervals: 预测的异常区间列表 [[start1, end1], [start2, end2], ...]
        gt_intervals: 真实的异常区间列表 [[start1, end1], [start2, end2], ...]
        ts_length: 时间序列总长度

    Returns:
        f1_score: Point-Adjust F1分数
        precision: 精确率
        recall: 召回率
        tp: 真正例数量
        fp: 假正例数量
        fn: 假负例数量
    """
    # 先合并重叠的gt_intervals
    # gt_intervals = merge_overlapping_intervals(gt_intervals)
    
    # 创建预测和真实的点标签序列
    pred_labels = np.zeros(ts_length, dtype=bool)
    gt_labels = np.zeros(ts_length, dtype=bool)

    # 填充预测标签
    for start, end in pred_intervals:
        pred_labels[start : end + 1] = True

    # 填充真实标签
    gt_intervals_after_enlarge = []
    for start, end in gt_intervals:
        start = max(start - 5, 0)
        end = min(end + 5, ts_length - 1)
        gt_labels[start : end + 1] = True
        gt_intervals_after_enlarge.append([start, end])

    # 执行point adjustment
    adjusted_pred_labels = np.copy(pred_labels)
    for start, end in gt_intervals_after_enlarge:
        # 如果在真实异常区间内有任何一个点被预测为异常
        if np.any(pred_labels[start : end + 1]):
            # 则将整个区间都标记为预测正确
            adjusted_pred_labels[start : end + 1] = True
        # else:
        #     # 否则整个区间都标记为预测错误
        #     # adjusted_pred_labels[start:end+1] = False
        #     pass

    # 计算TP、FP、FN
    tp = np.sum(np.logical_and(adjusted_pred_labels, gt_labels))
    fp = np.sum(np.logical_and(adjusted_pred_labels, ~gt_labels))  # 真实为0 预测为1
    fn = np.sum(np.logical_and(~adjusted_pred_labels, gt_labels))  # 真实为1 预测为0

    # 计算precision和recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # 计算F1
    f1_score = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return f1_score, precision, recall, int(tp), int(fp), int(fn)


def load_model(model_path: str) -> Tuple[Any, Any]:
    """
    加载模型和处理器

    Args:
        model_path: 模型路径
        model_type: 模型类型，可选值：
            - "auto": 自动检测模型类型
            - "qwen-vl": Qwen-VL模型
            - "qwen": Qwen模型
            - "other": 其他类型模型
    """

    # 读取config.json获取模型架构
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
        model_type = config.get("model_type", None)
    else:
        model_type = None
    print(f"Loading model from {model_path} with type {model_type}")

    if model_type == "qwen2_5_vl":
        # 设置图像处理的参数
        min_pixels = 256 * 28 * 28  # 最小像素数
        max_pixels = 1280 * 28 * 28  # 最大像素数

        # 加载处理器和模型
        processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=True,
        )

        # 根据config.json中的架构类型加载对应的模型类
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            # attn_implementation="flash_attention_2",
            device_map="auto",
        )
    else:
        processor = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = Qwen2ForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype="auto",
        )
    return model, model_type, processor


def process_input(
    model_type: str, processor: Any, prompt: str, image_path: str
) -> Dict:
    """
    处理输入，根据模型类型返回适当的输入格式

    Args:
        model_type: 模型类型
        processor: 处理器（可能是tokenizer或processor）
        prompt: 提示词
        image_bytes: 图像字节数据（如果有的话）
    """
    print(model_type)
    if model_type == "qwen2_5_vl" and image_path is not None:
        # 构建消息格式
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        # 使用处理器处理输入
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        # inputs = processor(text=text, return_tensors="pt")
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return inputs
    elif model_type == "qwen2_5_vl" and image_path is None:
        # 构建消息格式
        messages = [
            {
                "role": "user",
                "content": [
                    # {"type": "image", "image": image_base64},
                    {"type": "text", "text": prompt}
                ],
            }
        ]
        # 使用处理器处理输入
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # image_inputs, video_inputs = process_vision_info(messages)
        # inputs = processor(text=text, return_tensors="pt")
        inputs = processor(
            text=[text],
            # images=image_inputs,
            # videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return inputs
    else:
        messages = [
            {
                "role": "system",
                "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
            },
            {"role": "user", "content": prompt},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return processor([text], return_tensors="pt")


def vus_scores(score, labels=None, slidingWindow=9, gt_intervals=None, ts_length=None):
    """
    计算VUS_PR和VUS_ROC指标
    
    Args:
        score: 异常分数数组
        labels: 真实标签数组（可选，如果提供则直接使用）
        slidingWindow: 滑动窗口大小，默认为10
        gt_intervals: 真实的异常区间列表 [[start1, end1], [start2, end2], ...]（可选）
        ts_length: 时间序列总长度（当使用gt_intervals时必需）
        
    Returns:
        vus_pr: VUS_PR指标
        vus_roc: VUS_ROC指标
    """
    # 如果提供了gt_intervals，则从区间创建标签
    if gt_intervals is not None and ts_length is not None:
        if len(score) == 0:
            return 0.0, 0.0
        
        # 创建真实标签序列
        labels = np.zeros(ts_length, dtype=int)
        for start, end in gt_intervals:
            # 确保索引在有效范围内
            start = max(0, min(start, ts_length - 1))
            end = max(start, min(end, ts_length - 1))
            labels[start:end+1] = 1
    
    # 如果既没有提供labels也没有提供gt_intervals，返回0
    if labels is None:
        return 0.0, 0.0
    
    if np.sum(labels) == 0:
        return 0.0, 0.0
    
    # Score normalization
    score = MinMaxScaler(feature_range=(0,1)).fit_transform(score.reshape(-1,1)).ravel()
    # score = np.array([score[0]]*math.ceil((slidingWindow-1)/2) + list(score) + [score[-1]]*((slidingWindow-1)//2))
    
    # 在labels前后各补充slidingWindow//2个0
    # padding_size = slidingWindow // 2
    # labels = np.array([0] * padding_size + list(labels) + [0] * padding_size)
    
    print(score,len(score))
    print(labels,len(labels))
    results = get_metrics(score, labels, metric='all', slidingWindow=slidingWindow) # default metric='vus'

    for metric in results.keys():
        print(metric, ':', results[metric])
    return results['VUS_PR'], results['VUS_ROC']


def calculate_best_f1_from_anomaly_scores(anomaly_scores: np.ndarray, gt_intervals: List[List[int]], ts_length: int) -> Tuple[float, float, float, int, int, int, float]:
    """
    根据异常分数和真实异常区间，计算最佳F1分数及对应的阈值
    
    Args:
        anomaly_scores: 异常分数数组，每个点被检测为异常的次数
        gt_intervals: 真实的异常区间列表 [[start1, end1], [start2, end2], ...]
        ts_length: 时间序列总长度
        
    Returns:
        best_f1: 最佳F1分数
        best_precision: 对应的精确率
        best_recall: 对应的召回率
        best_tp: 对应的真正例数量
        best_fp: 对应的假正例数量
        best_fn: 对应的假负例数量
        best_threshold: 对应的最佳阈值
    """
    # 如果没有异常分数，返回零值
    if len(anomaly_scores) == 0:
        return 0.0, 0.0, 0.0, 0, 0, 0, 0.0
    
    # 计算阈值范围：从最小值-1到最大值+1，平均分成100份
    min_score = np.min(anomaly_scores)
    max_score = np.max(anomaly_scores)
    threshold_min = min_score - 1.0
    threshold_max = max_score + 1.0
    
    # 生成100个均匀分布的阈值
    possible_thresholds = np.linspace(threshold_min, threshold_max, 100)
    
    # 初始化最佳F1及相关指标
    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_tp = 0
    best_fp = 0
    best_fn = 0
    best_threshold = 0.0
    
    # 对每个可能的阈值计算F1分数
    for threshold in possible_thresholds:
        # 根据阈值生成预测区间
        pred_intervals = []
        in_anomaly = False
        start_idx = None
        
        for i in range(ts_length):
            if anomaly_scores[i] >= threshold and not in_anomaly:
                # 开始一个新的异常区间
                in_anomaly = True
                start_idx = i
            elif (anomaly_scores[i] < threshold or i == ts_length - 1) and in_anomaly:
                # 结束当前异常区间
                in_anomaly = False
                end_idx = i - 1 if anomaly_scores[i] < threshold else i
                pred_intervals.append([start_idx, end_idx])
        
        # 计算当前阈值下的F1分数
        f1, precision, recall, tp, fp, fn = point_adjust_f1(
            pred_intervals, gt_intervals, ts_length
        )
        print(f1, precision, recall, tp, fp, fn, threshold)
        # 更新最佳F1及相关指标
        if f1 > best_f1:
            best_f1 = f1
            best_precision = precision
            best_recall = recall
            best_tp = tp
            best_fp = fp
            best_fn = fn
            best_threshold = threshold
    
    return best_f1, best_precision, best_recall, best_tp, best_fp, best_fn, best_threshold


def parse_image_curve_info(image_path: Union[str, None]) -> Union[Tuple[str, int, int, int], None]:
    """
    从图片路径中解析原始曲线ID、总长度以及该样本在原始时序中的[start, end]（闭区间）。

    期望文件名形如：<curve_id>_<length>_<start>_<end>.<ext>
    例如：
    - t6efa3a07-4544-34a0-b921-a155bd1a05e8_29027_2000_2999.png
    - real_1_length_start_end.csv
    """
    if not image_path:
        return None
    try:
        base = os.path.basename(image_path)
        name, ext = os.path.splitext(base)
        
        # 按下划线分割文件名
        parts = name.split('_')
        
        if len(parts) >= 4:
            # 格式：<curve_id>_<length>_<start>_<end>
            curve_id = '_'.join(parts[:-3])  # 除了最后三个部分，其余都是curve_id
            total_length = int(parts[-3])    # 倒数第三个是length
            start_index = int(parts[-2])     # 倒数第二个是start index
            end_index = int(parts[-1])       # 倒数第一个是end index
            return curve_id, total_length, start_index, end_index
        
        return None
    except Exception:
        return None


def _ensure_array_length(arr: np.ndarray, target_length: int) -> np.ndarray:
    """确保一维numpy数组长度至少为target_length，不足则在末尾用0填充。"""
    if arr.shape[0] >= target_length:
        return arr
    pad_width = target_length - arr.shape[0]
    return np.pad(arr, (0, pad_width), mode="constant")


def z_score_normalize(data: np.ndarray) -> np.ndarray:
    """
    对输入数据进行z-score标准化
    
    Args:
        data: 输入的一维numpy数组
        
    Returns:
        标准化后的数组
    """
    if len(data) == 0:
        return data
    
    mean = np.mean(data)
    std = np.std(data)
    
    if std == 0:
        # 如果标准差为0，返回零数组
        return np.zeros_like(data)
    
    return (data - mean) / std


def main(TYPE: str = "image"):
    parser = argparse.ArgumentParser(
        description="Evaluate model on time series anomaly detection"
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the model"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="../data/ts_figure_eval.parquet",
        help="Path to the evaluation data",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./results_syn.json",
        help="Path to save the results",
    )
    parser.add_argument(
        "--num_predictions",
        type=int,
        default=1,
        help="Number of predictions to make for each time series",
    )
    parser.add_argument(
        "--resize",
        type=float,
        default=1,
        help="Resize factor for prediction intervals",
    )
    args = parser.parse_args()

    # 加载模型
    print(f"Loading model from {args.model_path}...")
    model, model_type, processor = load_model(args.model_path)

    # 加载评估数据
    print(f"Loading evaluation data from {args.data_path}...")
    with open(args.data_path, "r") as f:
        df = json.load(f)

    # 初始化结果收集容器
    results = []

    # 原始曲线级别的聚合结构
    curve_to_anomaly_scores: Dict[str, np.ndarray] = {}
    curve_to_gt_intervals: Dict[str, List[List[int]]] = {}
    curve_to_ts_length: Dict[str, int] = {}
    curve_to_samples: Dict[str, List[Dict[str, Any]]] = {}
    # try:
    #     with open("./data/eval_label.json", "r") as f:
    #         label = json.load(f)
    # except:
    #     label = [{"type": ""} for i in range(len(df))]
    for item in tqdm(df, desc="Processing samples"):
        try:
            image_path = item["images"][
                0
            ]
        except:
            image_path = None

        prompt = item["messages"][0]["content"]
        if (
            "intervals"
            not in prompt
        ):
            continue
        
        # 从solution中提取真实的异常区间
        gt_intervals = extract_anomaly_intervals(item["messages"][1]["content"])
        if gt_intervals is None:
            gt_intervals = []
            
        # 从图片路径中解析时间序列信息
        parsed = parse_image_curve_info(image_path)
        if parsed is not None:
            curve_id, total_length, seg_start, seg_end = parsed
            ts_length = seg_end - seg_start + 1  # 计算当前窗口的时间序列长度
        else:
            curve_id = None
            total_length = 1000
            seg_start = 0
            seg_end = 999
            ts_length = 1000  # 如果无法解析，使用默认值
        
        # 初始化异常分数数组（记录每个点被检测为异常的次数）
        # 如果能够解析图片路径，使用总长度；否则使用窗口长度
        if parsed is not None:
            curve_id, total_length, seg_start, seg_end = parsed
            anomaly_scores = np.zeros(total_length)
        else:
            anomaly_scores = np.zeros(ts_length)
        
        # 多次预测并累积异常分数（样本内）
        all_pred_intervals = []
        for i in range(args.num_predictions):
            print(f"Prediction {i+1}/{args.num_predictions}")
            
            inputs = process_input(model_type, processor, prompt, image_path)
            inputs = inputs.to(model.device)
            
            # 将输入张量转换为模型的数据类型
            # for key, value in inputs.items():
            #     print(key, value.dtype)
            #     if key == "pixel_values":
            #         print("ttt")
            #         inputs[key] = value.to(dtype=torch.bfloat16)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                generated_ids = model.generate(**inputs, max_new_tokens=512, repetition_penalty=1.1)

            # generated_ids = model.generate(
            #     **inputs, max_new_tokens=512, repetition_penalty=1.1
            # )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            
            # 提取预测的异常区间
            pred_intervals = extract_anomaly_intervals(response[0])
            if pred_intervals is None:
                pred_intervals = []
            
            pred_intervals = [[int(item[0]*args.resize), int(item[1]*args.resize)] for item in pred_intervals]
            all_pred_intervals.append(pred_intervals)
            
            # 更新异常分数 - 映射到全局索引
            if parsed is not None:
                curve_id, total_length, seg_start, seg_end = parsed
                for start, end in pred_intervals:
                    # 将窗口内的相对索引映射到全局索引
                    g_start = seg_start + start
                    g_end = seg_start + end
                    # 确保索引在有效范围内
                    g_start = max(0, min(g_start, total_length - 1))
                    g_end = max(g_start, min(g_end, total_length - 1))
                    anomaly_scores[g_start:g_end+1] += 1
            else:
                # 如果无法解析，使用窗口内的相对索引
                for start, end in pred_intervals:
                    start = max(0, min(start, ts_length - 1))
                    end = max(start, min(end, ts_length - 1))
                    anomaly_scores[start:end+1] += 1
        
        # 将gt_intervals也映射到全局索引（与pred_intervals保持一致）
        gt_intervals_global = []
        if parsed is not None:
            curve_id, total_length, seg_start, seg_end = parsed
            for start, end in gt_intervals:
                # 将窗口内的相对索引映射到全局索引
                g_start = seg_start + start
                g_end = seg_start + end
                # 确保索引在有效范围内
                g_start = max(0, min(g_start, total_length - 1))
                g_end = max(g_start, min(g_end, total_length - 1))
                gt_intervals_global.append([g_start, g_end])
        else:
            # 如果无法解析，使用窗口内的相对索引
            for start, end in gt_intervals:
                start = max(0, min(start, ts_length - 1))
                end = max(start, min(end, ts_length - 1))
                gt_intervals_global.append([start, end])

        print("All predictions:", all_pred_intervals)
        print("Ground truth (global):", gt_intervals_global)

        # 保存结果（简化版本，不包含样本级F1计算）
        results.append(
            {
                "all_predictions": all_pred_intervals,
                "ground_truth": gt_intervals_global,
                # "anomaly_scores": anomaly_scores.tolist(),
                # "normalized_anomaly_scores": normalized_anomaly_scores.tolist(),
                "image_path": image_path,
            }
        )
        # break

        # ========= 将样本映射回原始曲线进行聚合 =========
        if parsed is not None:
            curve_id, total_length, seg_start, seg_end = parsed
            # 使用图片路径中的总长度信息
            curve_to_ts_length[curve_id] = total_length

            # 初始化或扩展该曲线的异常分数数组
            curve_scores = curve_to_anomaly_scores.get(curve_id)
            if curve_scores is None:
                curve_scores = np.zeros(total_length, dtype=float)
            curve_scores = _ensure_array_length(curve_scores, total_length)

            # 直接累加样本级别的异常分数（已经是全局索引）
            curve_scores += anomaly_scores

            curve_to_anomaly_scores[curve_id] = curve_scores

            # 将GT区间映射到原始索引并聚合
            gt_list_global = curve_to_gt_intervals.get(curve_id, [])
            for start, end in gt_intervals:
                g_start = seg_start + start
                g_end = seg_start + end
                # 确保索引在有效范围内
                g_start = max(0, min(g_start, total_length - 1))
                g_end = max(g_start, min(g_end, total_length - 1))
                gt_list_global.append([g_start, g_end])
            curve_to_gt_intervals[curve_id] = gt_list_global

            # 按曲线收集样本记录（可选，用于调试与输出）
            lst = curve_to_samples.get(curve_id, [])
            lst.append({
                "image_path": image_path,
                "segment_start": seg_start,
                "segment_end": seg_end,
            })
            curve_to_samples[curve_id] = lst
    # 不再计算总体指标，只基于原始曲线聚合计算F1

    # ======== 基于原始曲线的F1计算并求平均 ========
    per_curve_results = []
    for curve_id, scores in curve_to_anomaly_scores.items():
        ts_len = curve_to_ts_length.get(curve_id, scores.shape[0])
        scores = _ensure_array_length(scores, ts_len)
        
        # 对曲线级别的异常分数进行z-score标准化
        # normalized_scores = z_score_normalize(scores)
        
        # 去重并合并重叠的GT区间
        raw_gt = curve_to_gt_intervals.get(curve_id, [])
        # 先规范化并去重完全相同的区间
        normalized = []
        seen = set()
        for s, e in raw_gt:
            if s > e:
                s, e = e, s
            key = (int(s), int(e))
            if key not in seen:
                seen.add(key)
                normalized.append([int(s), int(e)])
        
        # 然后合并重叠区间
        normalized = merge_overlapping_intervals(normalized)

        # 使用标准化后的分数计算F1
        print(normalized)
        f1_c, p_c, r_c, tp_c, fp_c, fn_c, thr_c = calculate_best_f1_from_anomaly_scores(
            scores, normalized, ts_len
        )
        
        # 计算VUS指标
        vus_pr_c, vus_roc_c = vus_scores(scores, gt_intervals=normalized, ts_length=ts_len, slidingWindow=9)
        
        per_curve_results.append({
            "curve_id": curve_id,
            "f1": f1_c,
            "precision": p_c,
            "recall": r_c,
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "best_threshold": float(thr_c),
            "vus_pr": vus_pr_c,
            "vus_roc": vus_roc_c,
            "ts_length": ts_len,
            "num_gt_intervals": len(normalized),
            "num_samples": len(curve_to_samples.get(curve_id, [])),
            "anomaly_scores": scores.tolist(),
        })

    # 只计算有异常区间的曲线的F1平均值
    curves_with_anomalies = [d for d in per_curve_results if d["num_gt_intervals"] > 0]
    avg_curve_f1 = float(np.mean([d["f1"] for d in curves_with_anomalies])) if curves_with_anomalies else 0.0
    
    # 计算precision和recall的平均值
    avg_curve_precision = float(np.mean([d["precision"] for d in curves_with_anomalies])) if curves_with_anomalies else 0.0
    avg_curve_recall = float(np.mean([d["recall"] for d in curves_with_anomalies])) if curves_with_anomalies else 0.0
    
    # 计算VUS指标的平均值
    avg_curve_vus_pr = float(np.mean([d["vus_pr"] for d in curves_with_anomalies])) if curves_with_anomalies else 0.0
    avg_curve_vus_roc = float(np.mean([d["vus_roc"] for d in curves_with_anomalies])) if curves_with_anomalies else 0.0

    print("\nPer-curve Results (mapped back to original indices):")
    print(f"Total Curves: {len(per_curve_results)}")
    print(f"Curves with Anomalies: {len(curves_with_anomalies)}")
    print(f"Average of per-curve Best F1 (only curves with anomalies): {avg_curve_f1:.4f}")
    print(f"Average of per-curve Precision (only curves with anomalies): {avg_curve_precision:.4f}")
    print(f"Average of per-curve Recall (only curves with anomalies): {avg_curve_recall:.4f}")
    print(f"Average of per-curve VUS_PR (only curves with anomalies): {avg_curve_vus_pr:.4f}")
    print(f"Average of per-curve VUS_ROC (only curves with anomalies): {avg_curve_vus_roc:.4f}")

    # 保存详细结果
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(
            {
                "overall_curve_level": {
                    "num_curves": len(per_curve_results),
                    "num_curves_with_anomalies": len(curves_with_anomalies),
                    "avg_best_f1": avg_curve_f1,
                    "avg_precision": avg_curve_precision,
                    "avg_recall": avg_curve_recall,
                    "avg_vus_pr": avg_curve_vus_pr,
                    "avg_vus_roc": avg_curve_vus_roc,
                },
                "per_curve": per_curve_results,
                "samples": results,
            },
            f,
            indent=2,
        )

    print(f"\nDetailed results saved to {args.output_path}")


if __name__ == "__main__":
    main(TYPE="text")
    # print(point_adjust_f1([[46,55]], [[49,55]], 200))
    # print(calculate_best_f1_from_anomaly_scores(np.array([1,2,3,4,2]), [[2,3]], 5))
    # print(merge_overlapping_intervals([[2,3],[5,6]]))
