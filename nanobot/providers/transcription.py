"""使用 Groq 实现语音转文字的 Provider。"""

import os
from pathlib import Path

import httpx
from loguru import logger


class GroqTranscriptionProvider:
    """
    基于 Groq Whisper API 的音频转写 Provider。

    适合在机器人、命令行工具或后台任务中，将本地音频文件快速转换为文本。

    使用示例:
        ```python
        import asyncio
        from nanobot.providers.transcription import GroqTranscriptionProvider

        async def main():
            provider = GroqTranscriptionProvider(api_key="your_groq_api_key")
            text = await provider.transcribe("examples/demo.mp3")
            print(text)

        asyncio.run(main())
        ```

    也可以不显式传入 `api_key`，而是通过环境变量 `GROQ_API_KEY` 自动读取。
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        self.api_url = "https://api.groq.com/openai/v1/audio/transcriptions"

    async def transcribe(self, file_path: str | Path) -> str:
        """
        使用 Groq 将指定音频文件转写为文本。

        Args:
            file_path: 待转写音频文件的路径，支持 `str` 或 `Path`。

        Returns:
            转写后的文本内容。
            如果未配置 API Key、文件不存在，或请求过程中出现异常，则返回空字符串。
        """
        if not self.api_key:
            logger.warning("Groq API key not configured for transcription")
            return ""

        path = Path(file_path)
        if not path.exists():
            logger.error("Audio file not found: {}", file_path)
            return ""

        try:
            async with httpx.AsyncClient() as client:
                with open(path, "rb") as f:
                    # Groq 的音频转写接口要求以 multipart/form-data 方式提交文件和模型参数。
                    files = {
                        "file": (path.name, f),
                        "model": (None, "whisper-large-v3"),
                    }
                    # 使用 Bearer Token 进行鉴权。
                    headers = {
                        "Authorization": f"Bearer {self.api_key}",
                    }

                    response = await client.post(
                        self.api_url,
                        headers=headers,
                        files=files,
                        timeout=60.0
                    )

                    response.raise_for_status()
                    data = response.json()
                    # 接口成功时，转写文本通常位于返回结果的 text 字段。
                    return data.get("text", "")

        except Exception as e:
            logger.error("Groq transcription error: {}", e)
            return ""
