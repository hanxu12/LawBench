import os
import shlex
import shutil
import subprocess
import tempfile
from typing import Optional
import uuid

class QwenCodeAgentLawBench:
    """Agent for interacting with Qwen Code CLI to answer LawBench questions."""

    ANSWER_FILENAME = "answer.jsonl"

    def __init__(self, model_name: str = "glm-4.7", api_key: str | None = None, base_url: str | None = None):
        """Initialize the Qwen Code agent.

        Args:
            model_name: Name of the Qwen model to use.
            api_key: Optional API key for authentication.
            base_url: Optional base URL for the API.

        Raises:
            RuntimeError: If Qwen Code CLI is not found in PATH.
        """
        self.model_name = model_name
        self._api_key = api_key
        self._base_url = base_url
        self._validate_qwen_cli()

    def _validate_qwen_cli(self) -> None:
        """Validate that Qwen Code CLI is installed and accessible."""
        try:
            subprocess.run(["qwen", "--version"], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("Qwen Code CLI not found. Install it or add to PATH.")

    def _run_qwen_code(self, prompt: str, work_dir: str) -> str:
        """Execute Qwen Code CLI with the given prompt.

        Args:
            prompt: The prompt content.
            work_dir: Working directory for Qwen Code execution.

        Returns:
            The stdout output from Qwen Code.

        Raises:
            RuntimeError: If Qwen Code execution fails.
        """
        # Prepare environment variables
        env = os.environ.copy()

        # API Key - prefer parameter over environment variables
        if self._api_key:
            env["OPENAI_API_KEY"] = self._api_key

        # Model - use model_name parameter or fallback
        if self.model_name:
            env["OPENAI_MODEL"] = self.model_name
        elif "OPENAI_MODEL" not in env:
            env["OPENAI_MODEL"] = "glm-4.7"

        # Base URL - prefer parameter over environment variables
        if self._base_url:
            env["OPENAI_BASE_URL"] = self._base_url

        # Create logs directory if it doesn't exist (use absolute path)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        logs_dir = os.path.join(script_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)

        # Build command using echo piped to qwen, with output redirected to answer file
        escaped_instruction = shlex.quote(prompt)
        log_file = os.path.join(logs_dir, f"qwen-code-{uuid.uuid4().hex}.txt")
        cmd = f"echo {escaped_instruction} | qwen -y 2>&1 | tee {shlex.quote(log_file)}"

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=work_dir,
            env=env,
            shell=True
        )

        if result.returncode != 0:
            raise RuntimeError(f"Qwen Code failed: {result.stderr or result.stdout}")

        return result.stdout
    
    def _read_answer_from_file(self, work_dir: str) -> Optional[str]:
        """Read answer from the answer.jsonl file if it exists.
        
        Args:
            work_dir: Directory containing the answer file.
            
        Returns:
            The answer text if file exists, None otherwise.
        """
        answer_file = os.path.join(work_dir, self.ANSWER_FILENAME)
        if os.path.exists(answer_file):
            print(f"Reading answer from file: {answer_file}")
            with open(answer_file, "r", encoding="utf-8") as f:
                return f.read().strip()
        return None
    
    def answer_question(self, prompt: str) -> str:
        """Answer a question using Qwen Code CLI.

        Args:
            prompt: The prompt/question to answer.

        Returns:
            The answer text.

        Raises:
            RuntimeError: If Qwen Code execution fails.
        """
        work_dir = tempfile.mkdtemp()

        try:
            # Run Qwen Code with the prompt directly
            output = self._run_qwen_code(prompt, work_dir)

            # Try to read answer from file
            answer_text = self._read_answer_from_file(work_dir)

            if answer_text is None:
                print("Answer file not found, using stdout.")
                answer_text = output

            return answer_text
        finally:
            # Clean up
            shutil.rmtree(work_dir, ignore_errors=True)
