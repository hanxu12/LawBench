"""Run GPQA evaluation using Codex CLI agent."""

import argparse
import importlib.util
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping

from qwen_code_agent import QwenCodeAgentLawBench


class Config:
    """Configuration constants for the evaluation runner."""
    
    # Path
    EVAL_DIR = Path(__file__).resolve().parent.parent / "evaluation/evaluation_functions"
    EVALUATION_ROOT = Path(__file__).resolve().parent.parent / "evaluation"
    DATA_DIR = Path(__file__).resolve().parent.parent / "data/"
    OUTPUT_DIR = "./results"
    
    # Processing configurations
    CHUNK_SPLITS = 25
    DEFAULT_MODEL = "glm-4.7"
    DEFAULT_PROMPT_TYPE = "both"
    VALID_PROMPT_TYPES = ["zero-shot", "one-shot", "both"]


# Add evaluation directories to Python path
if Config.EVALUATION_ROOT.exists():
    sys.path.insert(0, str(Config.EVALUATION_ROOT))
if Config.EVAL_DIR.exists():
    sys.path.insert(0, str(Config.EVAL_DIR))


def load_eval_module(module_name: str):
    """Load an evaluation module dynamically.
    
    Args:
        module_name: Name of the module to load (without .py extension).
        
    Returns:
        The loaded module object.
        
    Raises:
        FileNotFoundError: If the module file doesn't exist.
        ImportError: If the module cannot be loaded.
    """
    module_path = Config.EVAL_DIR / f"{module_name}.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Evaluation module {module_name} not found at {module_path}")
    
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for module {module_name}")
    
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

EVAL_FUNC_MAP = {
    "3-6": ("jec_ac", "compute_jec_ac"),
    "1-2": ("jec_kd", "compute_jec_kd"),
    "3-2": ("cjft", "compute_cjft"),
    "3-8": ("flzx", "compute_flzx"),
    "1-1": ("ftcs", "compute_ftcs"),
    "2-2": ("jdzy", "compute_jdzy"),
    "3-7": ("jetq", "compute_jetq"),
    "3-3": ("ljp_accusation", "compute_ljp_accusation"),
    "3-1": ("ljp_article", "compute_ljp_article"),
    "3-4": ("ljp_imprison", "compute_ljp_imprison"),
    "3-5": ("ljp_imprison", "compute_ljp_imprison"),
    "2-3": ("wbfl", "compute_wbfl"),
    "2-6": ("xxcq", "compute_xxcq"),
    "2-1": ("wsjd", "compute_wsjd"),
    "2-4": ("zxfl", "compute_zxfl"),
    "2-7": ("yqzy", "compute_yqzy"),
    "2-8": ("lblj", "compute_lblj"),
    "2-5": ("ydlj", "compute_ydlj"),
    "2-9": ("sjjc", "compute_sjjc"),
    "2-10": ("sjjc", "compute_cfcy"),
}


def load_instruction_template() -> str:
    """Load the instruction template from instruction.md.

    Returns:
        The instruction template as a string.

    Raises:
        FileNotFoundError: If instruction.md doesn't exist.
    """
    instruction_path = Path(__file__).resolve().parent / "instruction.md"
    if not instruction_path.exists():
        raise FileNotFoundError(f"instruction.md not found at {instruction_path}")
    return instruction_path.read_text(encoding="utf-8")


class QwenCodeAnswerPredictor:
    """Predict answers for LawBench tasks using Codex CLI."""

    def __init__(
        self,
        task_ids: List[str] | None = None,
        chunk_start: int | None = None,
        chunk_end: int | None = None,
        model_name: str = Config.DEFAULT_MODEL,
        prompt_type: str = Config.DEFAULT_PROMPT_TYPE,
    ):
        """Initialize the Codex answer predictor.

        Args:
            task_ids: List of specific task IDs to process (e.g., ["3-6", "1-2"]). None = all.
            chunk_start: Starting chunk index to process within each task (0-24). If None, starts from 0.
            chunk_end: Ending chunk index to process within each task (exclusive). If None, processes all chunks.
            model_name: Name of the Codex model to use.
            prompt_type: Type of prompt to use (zero-shot, one-shot, or both).
        """
        self.model_name = model_name
        self.prompt_type = prompt_type
        self.task_ids = task_ids
        self.chunk_start = chunk_start
        self.chunk_end = chunk_end
        self.agent = QwenCodeAgentLawBench(model_name=model_name)

        # Determine which data directories to use based on prompt_type
        self.data_dirs = self._get_data_dirs()

    def _get_data_dirs(self) -> List[Path]:
        """Get the data directories based on prompt_type.

        Returns:
            List of data directories to process.
        """
        base_data_dir = Config.DATA_DIR

        if self.prompt_type == "zero-shot":
            return [base_data_dir / "zero_shot"]
        elif self.prompt_type == "one-shot":
            return [base_data_dir / "one_shot"]
        elif self.prompt_type == "both":
            return [base_data_dir / "zero_shot", base_data_dir / "one_shot"]
        else:
            raise ValueError(f"Invalid prompt_type: {self.prompt_type}")
    
    def _build_prompt(self, input_lines: List[str], chunk_size: int) -> str:
        """Build the prompt for Codex.

        Args:
            input_lines: List of JSON-formatted input lines.
            chunk_size: Number of items in the chunk.

        Returns:
            The formatted instruction string.
        """
        instruction_template = load_instruction_template()
        prompt = "\n".join(input_lines)
        instruction = instruction_template.replace("{N}", str(chunk_size))
        instruction = instruction.replace("{prompt}", prompt)
        return instruction
    
    def _parse_predictions(self, prediction_text: str) -> Dict[str, str]:
        """Parse prediction text into a dictionary mapping IDs to answers.
        
        Args:
            prediction_text: Raw prediction output from Codex.
            
        Returns:
            Dictionary mapping IDs to their predicted answers.
        """
        predictions_by_id = {}
        prediction_lines = prediction_text.strip().splitlines()
        
        for line in prediction_lines:
            pred = line.strip()
            if not pred:
                continue
            try:
                pred_json = json.loads(pred)
            except json.JSONDecodeError:
                print(f"Skipping invalid prediction line: {pred}")
                continue

            if isinstance(pred_json, dict):
                pred_id = pred_json.get("id")
                if pred_id is None:
                    print(f"Skipping prediction JSON without 'id': {pred}")
                    continue
                answer = pred_json.get("answer", "")
                predictions_by_id[str(pred_id)] = "" if answer is None else str(answer)
                continue

            if isinstance(pred_json, list):
                for item in pred_json:
                    if not isinstance(item, dict):
                        continue
                    pred_id = item.get("id")
                    if pred_id is None:
                        continue
                    answer = item.get("answer", "")
                    predictions_by_id[str(pred_id)] = "" if answer is None else str(answer)
                continue

            print(f"Skipping non-object prediction JSON: {pred}")
            continue
                
        return predictions_by_id
    
    def _process_chunk(
        self,
        task_items: List[dict],
        chunk_idx: int,
        eval_func,
        timestamp: str
    ) -> float:
        """Process a chunk of task items.

        Args:
            task_items: List of task items to process.
            chunk_idx: Index of this chunk.
            eval_func: Evaluation function to use.
            timestamp: Timestamp for logging.

        Returns:
            The score for this chunk.
        """
        # Build input for Codex
        eval_inputs = []
        input_lines = []

        for idx, task_item in enumerate(task_items):
            question_text = f"{task_item.get('instruction','')}\n{task_item.get('question','')}".strip()
            input_obj = {
                "id": str(idx),
                "q": question_text
            }
            input_lines.append(json.dumps(input_obj, ensure_ascii=False))
            eval_inputs.append({
                "id": str(idx),
                "origin_prompt": question_text,
                "refr": task_item.get("answer", ""),
            })
        
        # Get prediction from Qwen Code
        prompt = self._build_prompt(input_lines, len(task_items))
        try:
            prediction = self.agent.answer_question(prompt)
        except RuntimeError as e:
            print(f"Failed to get prediction: {e}")
            raise
        
        # Log debug information
        debug_path = Path(Config.OUTPUT_DIR) / f"prediction_debug_{chunk_idx}_{timestamp}.log"
        with debug_path.open("a", encoding="utf-8") as f:
            f.write(f"=== Chunk {chunk_idx} ===\n{prediction}\n")
    
        
        # Parse predictions
        predictions_by_id = self._parse_predictions(prediction)
        
        # Match predictions to eval inputs
        for eval_input in eval_inputs:
            eval_input["prediction"] = predictions_by_id.get(eval_input["id"], "")
    

        # Evaluate - change to evaluation directory first
        original_cwd = os.getcwd()
        try:
            eval_dir = str(Config.EVALUATION_ROOT.resolve())
            os.chdir(eval_dir)
            # Debug: verify utils directory exists
            if not os.path.exists('utils'):
                print(f"WARNING: 'utils' directory not found in {eval_dir}")
                print(f"Current directory: {os.getcwd()}")
                print(f"Directory contents: {os.listdir('.')}")
            eval_result = eval_func(eval_inputs)
        finally:
            os.chdir(original_cwd)
        score = eval_result.get("score", 0.0)
        print(f"Score: {score}")
        
        return score
    
    def _should_process_task(self, task_key: str) -> bool:
        """Determine if a task should be processed based on filters.

        Args:
            task_key: Task key in format "X-Y" (e.g., "3-6").

        Returns:
            True if task should be processed, False otherwise.
        """
        # Check if task is in the allowed list
        if self.task_ids is not None:
            if task_key not in self.task_ids:
                return False

        return True

    def _process_task_file(
        self,
        task_file: Path,
        scores_by_task: Dict[str, float],
    ) -> None:
        """Process a single task file.

        Args:
            task_file: Path to the task JSON file.
            scores_by_task: Dictionary to accumulate scores by task (including chunks).
        """
        task_key = task_file.stem

        if task_key not in EVAL_FUNC_MAP:
            print(f"Unknown task key {task_key}, skipping {task_file}")
            return

        eval_module, eval_func = EVAL_FUNC_MAP[task_key]
        eval_module_obj = load_eval_module(eval_module)

        if not hasattr(eval_module_obj, eval_func):
            raise AttributeError(f"{eval_module_obj.__name__} has no function {eval_func}")

        eval_func_ = getattr(eval_module_obj, eval_func)

        with task_file.open("r", encoding="utf-8") as f:
            task_json = json.load(f)

        total = len(task_json)
        if total == 0:
            return

        chunk_size = (total + Config.CHUNK_SPLITS - 1) // Config.CHUNK_SPLITS

        # Determine chunk range to process
        start_chunk = self.chunk_start if self.chunk_start is not None else 0
        end_chunk = self.chunk_end if self.chunk_end is not None else Config.CHUNK_SPLITS

        for chunk_idx in range(start_chunk, end_chunk):
            if chunk_idx >= Config.CHUNK_SPLITS:
                break

            start = chunk_idx * chunk_size
            end = min(start + chunk_size, total)

            if start >= end:
                break

            chunk_items = task_json[start:end]
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            score = self._process_chunk(
                chunk_items, chunk_idx, eval_func_, timestamp
            )
            # Store score with chunk identifier: task_key-chunk_idx
            chunk_task_key = f"{task_key}-{chunk_idx}"
            scores_by_task[chunk_task_key] = score
	    
    def _summarize_scores(
        self,
        scores_by_task: Mapping[str, float],
        *,
        prompt_label: str,
        run_timestamp: str,
    ) -> Dict[str, Any]:
        """Build summary statistics for a single prompt setting.

        Args:
            scores_by_task: Dictionary mapping task keys (including chunks) to scores.
            prompt_label: Human-readable prompt label (e.g., "zero-shot", "one-shot").
            run_timestamp: ISO timestamp string to store in results.

        Returns:
            Dictionary containing summary results for saving to file.
        """
        if not scores_by_task:
            print("No scores to summarize.")
            return {}

        # Group by base task (without chunk suffix)
        base_task_scores: Dict[str, List[float]] = defaultdict(list)
        chunk_scores: Dict[str, float] = {}

        for task_key, score in scores_by_task.items():
            # Store individual chunk scores
            chunk_scores[task_key] = score

            # Extract base task key (remove chunk suffix like -0, -1, etc.)
            parts = task_key.rsplit("-", 1)
            base_key = parts[0]
            base_task_scores[base_key].append(score)

        # Build results dictionary
        results: Dict[str, Any] = {
            "individual_chunk_scores": chunk_scores,
            "task_averages": {},
            "overall_average": 0.0,
            "config": {
                "prompt_type": prompt_label,
                "chunk_start": self.chunk_start,
                "chunk_end": self.chunk_end,
                "model_name": self.model_name,
                "timestamp": run_timestamp,
            }
        }

        # Print per-task averages and add to results
        for base_key, scores in sorted(base_task_scores.items()):
            avg_score = sum(scores) / len(scores) if scores else 0.0
            results["task_averages"][base_key] = {
                "average_score": avg_score,
                "num_chunks": len(scores),
                "chunk_scores": scores
            }
            print(f"Task {base_key}: {len(scores)} chunks, average {avg_score:.4f}")

        # Overall average
        all_scores = list(scores_by_task.values())
        overall_avg = sum(all_scores) / len(all_scores)
        results["overall_average"] = overall_avg
        print(f"\nOverall average score: {overall_avg:.4f}")

        return results

    def _print_summary(self, scores_by_prompt: Mapping[str, Mapping[str, float]]) -> Dict[str, Any]:
        """Print summary statistics (optionally split by prompt type).

        Args:
            scores_by_prompt: Mapping prompt label -> scores_by_task.

        Returns:
            Results dictionary to save to file.
        """
        if not scores_by_prompt:
            print("No scores to summarize.")
            return {}

        run_timestamp = datetime.now().isoformat()

        if self.prompt_type != "both":
            prompt_label, scores_by_task = next(iter(scores_by_prompt.items()))
            print(f"\n===== Summary ({prompt_label}) =====")
            return self._summarize_scores(
                scores_by_task, prompt_label=prompt_label, run_timestamp=run_timestamp
            )

        results: Dict[str, Any] = {
            "by_prompt": {},
            "config": {
                "prompt_type": "both",
                "chunk_start": self.chunk_start,
                "chunk_end": self.chunk_end,
                "model_name": self.model_name,
                "timestamp": run_timestamp,
            },
        }

        for prompt_label in sorted(scores_by_prompt.keys()):
            print(f"\n===== Summary ({prompt_label}) =====")
            results["by_prompt"][prompt_label] = self._summarize_scores(
                scores_by_prompt[prompt_label],
                prompt_label=prompt_label,
                run_timestamp=run_timestamp,
            )

        return results

    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save evaluation results to a JSON file.

        Args:
            results: Dictionary containing evaluation results.
        """
        if not results:
            print("No results to save.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results_{self.model_name}_{timestamp}.json"
        output_path = Path(Config.OUTPUT_DIR) / filename

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\nResults saved to: {output_path}")
    
    def main(self) -> None:
        """Main execution method to run evaluation on all tasks."""
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

        print(f"Prompt type: {self.prompt_type}")
        print(f"Data directories: {self.data_dirs}")

        # First pass: collect all tasks to be executed
        tasks_to_execute = []
        for data_dir in self.data_dirs:
            if not data_dir.exists():
                print(f"Warning: Data directory {data_dir} does not exist, skipping.")
                continue

            for entry in data_dir.glob("*.json"):
                if not entry.is_file():
                    continue

                task_key = entry.stem
                if self._should_process_task(task_key):
                    prompt_label = {"zero_shot": "zero-shot", "one_shot": "one-shot"}.get(
                        data_dir.name, data_dir.name
                    )
                    tasks_to_execute.append((prompt_label, task_key, entry))

        # Print tasks to be executed
        print(f"\nTasks to execute ({len(tasks_to_execute)} total):")
        for prompt_label, task_key, entry in tasks_to_execute:
            print(f"  [{prompt_label}] {task_key}.json")

        scores_by_prompt: Dict[str, Dict[str, float]] = defaultdict(dict)

        # Process each data directory based on prompt_type
        for prompt_label, task_key, entry in tasks_to_execute:
            print(f"\nProcessing: [{prompt_label}] {task_key}.json")
            self._process_task_file(entry, scores_by_prompt[prompt_label])

        # Print summary and save results
        results = self._print_summary(scores_by_prompt)
        self._save_results(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("Run LawBench eval with Codex CLI")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="List of task IDs to process (e.g., 3-6 1-2 3-1). Default: all tasks."
    )
    parser.add_argument(
        "--chunk_start",
        type=int,
        default=None,
        help="Starting chunk index to process (0-24). E.g., 0 to start from chunk 0"
    )
    parser.add_argument(
        "--chunk_end",
        type=int,
        default=None,
        help="Ending chunk index to process (exclusive, 0-25). E.g., 10 to process chunks 0-9"
    )
    parser.add_argument(
        "--model_name",
        default=Config.DEFAULT_MODEL,
        help="Name of the Qwen Code model to use"
    )
    parser.add_argument(
        "--prompt_type",
        default=Config.DEFAULT_PROMPT_TYPE,
        choices=Config.VALID_PROMPT_TYPES,
        help="Type of prompt to use: zero-shot, one-shot, or both"
    )
    args = parser.parse_args()

    predictor = QwenCodeAnswerPredictor(
        task_ids=args.tasks,
        chunk_start=args.chunk_start,
        chunk_end=args.chunk_end,
        model_name=args.model_name,
        prompt_type=args.prompt_type,
    )
    predictor.main()
