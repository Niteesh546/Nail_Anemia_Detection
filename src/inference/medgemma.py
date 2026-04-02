"""
MedGemma integration for medical image analysis.

Provides an interface to Google's MedGemma model for research-grade
multimodal medical analysis of nail images.  Requires a valid API key
or local MedGemma installation.

NOTE: This is an experimental integration.  The primary production model
is the handcrafted-feature ensemble (see pipeline.py).
"""

import base64
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image


class MedGemmaAnalyzer:
    """Interface to MedGemma for nail image analysis.

    Designed for research and second-opinion analysis.  Not used in the
    primary prediction pipeline.

    Args:
        api_key: Google API key with MedGemma access.
        model_name: MedGemma model identifier.
        endpoint: API endpoint URL.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "medgemma-2b",
        endpoint: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        self.model_name = model_name
        self.endpoint = endpoint

        if not self.api_key:
            print(
                "⚠️  No API key set.  Set GOOGLE_API_KEY environment variable "
                "or pass api_key to MedGemmaAnalyzer."
            )

    def encode_image(self, image: str | Path | Image.Image) -> str:
        """Encode an image to base64 for the API."""
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def analyze(
        self,
        image: str | Path | Image.Image,
        prompt: Optional[str] = None,
    ) -> dict:
        """Send a nail image to MedGemma for analysis.

        Args:
            image: Nail image (path or PIL Image).
            prompt: Custom prompt. Defaults to anemia-analysis prompt.

        Returns:
            Dict with 'analysis', 'observations', 'confidence'.
        """
        if not self.api_key:
            return {
                "error": "No API key configured",
                "analysis": None,
                "observations": [],
            }

        if prompt is None:
            prompt = self._default_prompt()

        image_b64 = self.encode_image(image)

        try:
            import requests

            url = f"{self.endpoint}/models/{self.model_name}:generateContent"
            headers = {"Content-Type": "application/json"}
            params = {"key": self.api_key}

            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {
                                "inline_data": {
                                    "mime_type": "image/jpeg",
                                    "data": image_b64,
                                }
                            },
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 1024,
                },
            }

            response = requests.post(
                url, headers=headers, params=params, json=payload, timeout=30
            )
            response.raise_for_status()
            result = response.json()

            text = (
                result.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )

            return {
                "analysis": text,
                "raw_response": result,
                "model": self.model_name,
            }

        except ImportError:
            return {"error": "requests library not installed"}
        except Exception as e:
            return {"error": str(e), "analysis": None}

    @staticmethod
    def _default_prompt() -> str:
        return (
            "You are a medical image analysis assistant. Analyze this "
            "fingernail photograph for signs of anemia. Look for:\n"
            "1. Pallor (pale nail beds)\n"
            "2. Koilonychia (spoon-shaped nails)\n"
            "3. Reduced pinkness / redness\n"
            "4. Brittle or ridged nails\n\n"
            "Provide:\n"
            "- Overall assessment (likely anemic / possibly anemic / "
            "likely normal)\n"
            "- Key observations about nail colour and morphology\n"
            "- Confidence level (high / moderate / low)\n"
            "- Recommendation for follow-up\n\n"
            "Note: This is for research screening only. Always recommend "
            "confirmatory blood tests."
        )
