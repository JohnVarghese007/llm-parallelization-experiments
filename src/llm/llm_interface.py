class LLMInterface:
    """
    Minimal interface for generating text/code from an LLM.
    Supports an optional system prompt.
    """

    def __init__(self, client, model="gpt-4.1-mini", system_prompt: str | None = None):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt

    def generate(self, prompt: str, model: str | None = None, system_prompt: str | None = None) -> str:
        """
        Generate text from the LLM.
        Optional model override and optional system prompt override.
        """
        use_model = model if model is not None else self.model
        use_system = system_prompt if system_prompt is not None else self.system_prompt

        messages = []
        if use_system:
            messages.append({"role": "system", "content": use_system})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=use_model,
            messages=messages
        )

        return response.choices[0].message.content.strip()
