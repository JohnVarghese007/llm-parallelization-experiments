import subprocess
import re

class LLMInterface:
    """
    Minimal interface for generating text/code from an LLM.
    Supports an optional system prompt.
    """

    def __init__(self, client=None, model="gpt-4.1-mini",
                 system_prompt: str | None = None,
                 backend: str = "openai"):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.backend = backend

    @staticmethod
    def sanitize_cpp_output(text: str) -> str:
        # Remove only the fences, not the content inside
        text = text.replace("```cpp", "").replace("```", "")
    
        # Remove ANSI escapes
        text = re.sub(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])", "", text)


        # Keep printable characters
        text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t ")

        return text.strip()

    def generate(self, prompt: str,
                 model: str | None = None,
                 system_prompt: str | None = None) -> str:

        use_model = model if model is not None else self.model
        use_system = system_prompt if system_prompt is not None else self.system_prompt

        if self.backend == "openai":
            messages = []
            if use_system:
                messages.append({"role": "system", "content": use_system})
            messages.append({"role": "user", "content": prompt})

            response = self.client.chat.completions.create(
                model=use_model,
                messages=messages
            )

            raw = response.choices[0].message.content.strip()
            return LLMInterface.sanitize_cpp_output(raw)

        elif self.backend == "ollama":
            full_prompt = ""
            if use_system:
                full_prompt += use_system + "\n\n"
            full_prompt += prompt

            try:
                result = subprocess.run(
                    ["ollama", "run", use_model],
                    input=full_prompt.encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True
                )
                raw = result.stdout.decode("utf-8").strip()
                #print("RAW OUTPUT:\n", raw)   # <--- ADD THIS
                #print("SANITIZED OUTPUT:\n", LLMInterface.sanitize_cpp_output(raw))  # <--- ADD THIS
                return LLMInterface.sanitize_cpp_output(raw)
                #return raw

            except subprocess.CalledProcessError as e:
                return f"[Ollama Error]\n{e.stderr.decode('utf-8')}"

        else:
            raise ValueError(f"Unknown backend: {self.backend}")
