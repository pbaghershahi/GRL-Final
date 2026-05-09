from protocol import DataProto
from utils.reward_score import _default_compute_score
import torch
from collections import defaultdict
import json
import math
import re


def _brief_text(value, max_words=1100, truncate_from='head'):
    # GRPOLambda: keep validation reward diagnostics readable by truncating long decoded fields.
    words = str(value).split()
    if len(words) <= max_words:
        return str(value)
    if truncate_from == 'head':
        return " ".join(words[:max_words]) + " ..."
    else:
        return " ... " + " ".join(words[-max_words:])


class GraphRewardManager:
    """The reward manager.
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key='data_source',
        graph_metric_reward_weight=0.0,
        graph_metric_reward_metric='pagerank',
        graph_metric_reward_path=None,
        graph_metric_reward_train_path=None,
        graph_metric_reward_val_path=None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key
        # GRPOLambda: optional auxiliary reward that compares CoT node mentions with precomputed graph metrics.
        self.graph_metric_reward_weight = float(graph_metric_reward_weight or 0.0)
        if not 0.0 <= self.graph_metric_reward_weight <= 1.0:
            raise ValueError("graph_metric_reward_weight must be in [0, 1] when mixing correctness and metric rewards")
        self.graph_metric_reward_metric = graph_metric_reward_metric
        self.graph_metric_reward_path = graph_metric_reward_path
        self.graph_metric_reward_train_path = graph_metric_reward_train_path or graph_metric_reward_path
        self.graph_metric_reward_val_path = graph_metric_reward_val_path or graph_metric_reward_path
        self._graph_metric_by_split = {}

    @staticmethod
    def _normalize_split(split):
        split = str(split or "train").lower()
        if split in {"val", "valid", "validation", "test", "eval"}:
            return "val"
        return "train"

    def _metric_path_for_split(self, split):
        split = self._normalize_split(split)
        if split == "val":
            return self.graph_metric_reward_val_path
        return self.graph_metric_reward_train_path

    def _load_graph_metrics(self, split="train"):
        split = self._normalize_split(split)
        if split in self._graph_metric_by_split:
            return self._graph_metric_by_split[split]

        metric_path = self._metric_path_for_split(split)
        if self.graph_metric_reward_weight == 0.0 or not metric_path:
            self._graph_metric_by_split[split] = {}
            return self._graph_metric_by_split[split]

        with open(metric_path, "r") as f:
            records = json.load(f)
        # GRPOLambda: key metrics by original parquet row_index for fast lookup during reward computation.
        self._graph_metric_by_split[split] = {int(record["row_index"]): record for record in records}
        return self._graph_metric_by_split[split]

    @staticmethod
    def _reasoning_text(response_str):
        think_match = re.search(r"<think>(.*?)</think>", response_str, flags=re.IGNORECASE | re.DOTALL)
        if think_match:
            return think_match.group(1)

        markers = [
            r"\\boxed\s*\{",
            r"<answer>",
            r"final answer",
            r"therefore,?\s+the answer",
            r"the answer is",
        ]
        marker_positions = []
        for pattern in markers:
            match = re.search(pattern, response_str, flags=re.IGNORECASE | re.DOTALL)
            if match:
                marker_positions.append(match.start())
        if marker_positions:
            return response_str[: min(marker_positions)]
        return response_str

    @staticmethod
    def _neighbor_nonspace(text, start, step):
        i = start
        while 0 <= i < len(text):
            if not text[i].isspace():
                return text[i]
            i += step
        return ""

    @classmethod
    def _extract_node_mentions(cls, response_str, valid_nodes):
        reasoning = cls._reasoning_text(response_str)
        valid_node_set = {int(node) for node in valid_nodes if str(node).lstrip("-").isdigit()}
        if not valid_node_set:
            return []

        mentions = []
        arithmetic_ops = set("+-*/=%^")
        # GRPOLambda: match standalone non-negative integers, then reject decimals and arithmetic terms.
        for match in re.finditer(r"(?<!\d)\d+(?!\d)", reasoning):
            if (
                match.start() > 0
                and reasoning[match.start() - 1] == "."
                and match.start() > 1
                and reasoning[match.start() - 2].isdigit()
            ):
                continue
            if (
                match.end() < len(reasoning)
                and reasoning[match.end()] == "."
                and match.end() + 1 < len(reasoning)
                and reasoning[match.end() + 1].isdigit()
            ):
                continue
            prev_char = cls._neighbor_nonspace(reasoning, match.start() - 1, -1)
            next_char = cls._neighbor_nonspace(reasoning, match.end(), 1)
            if prev_char in arithmetic_ops or next_char in arithmetic_ops:
                continue

            value = int(match.group(0))
            if value in valid_node_set:
                mentions.append(value)
        return mentions

    @staticmethod
    def _normalize(values):
        total = float(sum(values))
        if total <= 0.0:
            return [1.0 / len(values) for _ in values] if values else []
        return [float(value) / total for value in values]

    @staticmethod
    def _kl_base2(p, q):
        return sum(pi * math.log2(pi / qi) for pi, qi in zip(p, q) if pi > 0.0 and qi > 0.0)

    @classmethod
    def _js_divergence_base2(cls, p, q):
        midpoint = [(pi + qi) / 2.0 for pi, qi in zip(p, q)]
        return 0.5 * cls._kl_base2(p, midpoint) + 0.5 * cls._kl_base2(q, midpoint)

    def _compute_graph_metric_reward(self, response_str, row_index, split="train"):
        if self.graph_metric_reward_weight == 0.0:
            return 0.0, 0.0, 0

        metric_record = self._load_graph_metrics(split).get(int(row_index))
        if metric_record is None:
            return 0.0, 0.0, 0

        metric_by_node = defaultdict(float)
        for graph_metric in metric_record.get("graph_metrics", []):
            for node, metrics in graph_metric.get("metrics", {}).items():
                if self.graph_metric_reward_metric not in metrics:
                    raise KeyError(
                        f"Metric {self.graph_metric_reward_metric!r} not found in graph_metrics for row {row_index}"
                    )
                metric_by_node[int(node)] += float(metrics[self.graph_metric_reward_metric])

        ordered_nodes = sorted(metric_by_node)
        mentions = self._extract_node_mentions(response_str, ordered_nodes)
        if not ordered_nodes or not mentions:
            return 0.0, 0.0, len(mentions)

        target_prob = self._normalize([metric_by_node[node] for node in ordered_nodes])
        mention_counts = defaultdict(int)
        for node in mentions:
            mention_counts[node] += 1
        mention_prob = self._normalize([mention_counts[node] for node in ordered_nodes])

        js_divergence = self._js_divergence_base2(target_prob, mention_prob)
        reward = max(0.0, min(1.0, 1.0 - js_divergence))
        return reward, js_divergence, len(mentions)

    def __call__(self, data: DataProto, return_dict=False):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            if return_dict:
                return {"reward": data.batch['rm_scores']}
            else:
                return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            non_tensor_batch = data_item.non_tensor_batch

            reward_model = non_tensor_batch.get('reward_model', None)
            ground_truth = None
            if isinstance(reward_model, dict):
                ground_truth = reward_model.get('ground_truth')
            if ground_truth is None:
                # GRPOLambda: accept graph parquet rows where the verifier target is stored directly as `answer`.
                ground_truth = non_tensor_batch.get('answer', non_tensor_batch.get('ground_truth'))
            if ground_truth is None:
                raise KeyError(
                    "Missing graph ground truth; expected one of reward_model.ground_truth, answer, or ground_truth"
                )

            # GRPOLambda: fall back to a graph-specific source tag when the dataset does not provide data_source.
            data_source = non_tensor_batch.get(self.reward_fn_key)
            if data_source is None:
                task_name = non_tensor_batch.get('task', 'graph')
                data_source = f'graph/{task_name}'

            # GRPOLambda: use the sample metadata itself as extra_info so graph scorers receive task- and graph-level context.
            extra_info = non_tensor_batch.get('extra_info', None)
            if extra_info is None:
                extra_info = {}
            else:
                extra_info = dict(extra_info)
            for key in ['task', 'source_file', 'direction', 'nodes', 'edges', 'samples', 'sample', 'answer_type', 'row_index', 'index', 'split']:
                if key in non_tensor_batch and key not in extra_info:
                    extra_info[key] = non_tensor_batch[key]
            if 'sample' not in extra_info and 'samples' in extra_info:
                # GRPOLambda: normalize the parquet column name to the verifier's expected key.
                extra_info['sample'] = extra_info['samples']

            extra_info['prompt'] = prompt_str
            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(score, dict):
                base_reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                base_reward = score
                # GRPOLambda: preserve the old logging name for the raw graph verifier score.
                reward_extra_info["score"].append(base_reward)

            reward = base_reward

            row_index = extra_info.get('row_index', extra_info.get('index'))
            metric_reward, metric_js, metric_mentions = (0.0, 0.0, 0)
            if self.graph_metric_reward_weight != 0.0:
                if row_index is not None:
                    split = extra_info.get('split', non_tensor_batch.get('split', 'train'))
                    metric_reward, metric_js, metric_mentions = self._compute_graph_metric_reward(
                        response_str, row_index, split=split
                    )
                    # GRPOLambda: mix correctness and CoT node-attention rewards so the terminal reward
                    # remains in [0, 1] when both components are in [0, 1].
                    reward = (1.0 - self.graph_metric_reward_weight) * reward + (
                        self.graph_metric_reward_weight * metric_reward
                )
                reward_extra_info["graph_metric_reward"].append(metric_reward)
                reward_extra_info["graph_metric_mentions"].append(metric_mentions)
                reward_extra_info["graph_metric_mixed_reward"].append(reward)
            # GRPOLambda: store the shaped reward under a new name; keep `score`/`reward`
            # available for raw verifier reward comparisons with old runs.
            reward_extra_info["mixed_reward"].append(reward)

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", _brief_text(prompt_str, truncate_from='tail'))
                print("[response]", _brief_text(response_str, truncate_from='tail'))
                print("[ground_truth]", _brief_text(ground_truth, truncate_from='tail'))
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", _brief_text(value))
                else:
                    print(f"[score]", _brief_text(score))
                if self.graph_metric_reward_weight != 0.0:
                    print(f"[graph_metric_reward]", _brief_text(metric_reward))
                    print(f"[graph_metric_mentions]", _brief_text(metric_mentions))

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
