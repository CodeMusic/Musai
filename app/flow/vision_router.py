"""
Vision Router Module

Intelligently routes requests to appropriate models based on content type.
Text-only requests go to [llm], image-containing requests go to [llm.vision].
"""

import re
from pathlib import Path
from typing import Any, Dict, Optional

from app.logger import logger


class VisionRouter:
    """
    Routes requests to appropriate models based on content analysis.

    Uses psychological principles for decision-making:
    - Perceptual awareness: Detects visual content
    - Cognitive load balancing: Distributes processing appropriately
    - Response optimization: Ensures optimal model selection
    """

    def __init__(self):
        self.image_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".bmp",
            ".tiff",
            ".webp",
            ".svg",
            ".ico",
        }
        self.image_patterns = [
            r"<img[^>]+>",
            r"!\[.*?\]\(.*?\)",
            r"data:image/[^;]+;base64,",
            r"\.(jpg|jpeg|png|gif|bmp|tiff|webp|svg|ico)",
            r"base64[^a-zA-Z0-9+/]*[a-zA-Z0-9+/]{20,}",  # Detect base64 content
            r"data:image/[^;]+;base64,[a-zA-Z0-9+/]{20,}",  # More specific base64 image
        ]

    def contains_visual_content(self, message: str) -> bool:
        """
        Analyzes message for visual content using perceptual awareness.

        Args:
            message: The message content to analyze

        Returns:
            True if visual content is detected, False otherwise
        """
        # Check for image file paths
        if any(ext in message.lower() for ext in self.image_extensions):
            logger.debug(f"🖼️ Detected image extension in message")
            return True

        # Check for image patterns (HTML img tags, markdown images, base64)
        for pattern in self.image_patterns:
            if re.search(pattern, message, re.IGNORECASE):
                logger.debug(f"🖼️ Detected image pattern: {pattern}")
                return True

        # Check for image-related keywords that suggest visual content
        visual_keywords = [
            "image",
            "picture",
            "photo",
            "screenshot",
            "capture",
            "visual",
            "chart",
            "graph",
            "diagram",
            "illustration",
            "screenshot",
            "snapshot",
            "thumbnail",
            "icon",
            "avatar",
            "logo",
            "banner",
            "header",
            "footer",
        ]

        message_lower = message.lower()
        for keyword in visual_keywords:
            if keyword in message_lower:
                logger.debug(f"🖼️ Detected visual keyword: {keyword}")
                return True

        # Check for base64 content more thoroughly
        if self._contains_base64_image(message):
            logger.debug(f"🖼️ Detected base64 image content")
            return True

        return False

    def _contains_base64_image(self, message: str) -> bool:
        """
        Specifically check for base64 encoded image content.

        Args:
            message: The message content to analyze

        Returns:
            True if base64 image content is detected
        """
        # Look for data URLs with image content
        data_url_pattern = r"data:image/[^;]+;base64,[a-zA-Z0-9+/=]+"
        if re.search(data_url_pattern, message, re.IGNORECASE):
            return True

        # Look for base64 content that might be image data
        base64_pattern = r"[a-zA-Z0-9+/]{50,}={0,2}"
        matches = re.findall(base64_pattern, message)

        # If we find long base64 strings, they might be images
        for match in matches:
            if len(match) > 100:  # Reasonable threshold for image data
                # Check if it's not just random text by looking for common image indicators
                if any(
                    indicator in message.lower()
                    for indicator in ["image", "photo", "screenshot", "base64"]
                ):
                    return True

        return False

    def route_request(self, message: str, **kwargs) -> Dict[str, Any]:
        """
        Routes request to appropriate model based on content analysis.

        Args:
            message: The message content
            **kwargs: Additional request parameters

        Returns:
            Dictionary with routing configuration
        """
        has_visual_content = self.contains_visual_content(message)

        if has_visual_content:
            logger.info(f"🖼️ Routing to vision model - visual content detected")
            return {
                "config": "llm.vision",
                "reason": "perceptual_awareness_detected_visual_content",
                "model_type": "vision",
            }
        else:
            logger.info(f"📝 Routing to text model - text-only content")
            return {
                "config": "llm",
                "reason": "cognitive_processing_text_only",
                "model_type": "text",
            }

    def get_optimal_config(self, message: str) -> str:
        """
        Returns the optimal configuration name for the given message.

        Args:
            message: The message content

        Returns:
            Configuration name ('llm' or 'llm.vision')
        """
        routing = self.route_request(message)
        return routing["config"]


def create_vision_router() -> VisionRouter:
    """
    Factory function to create a vision router instance.

    Returns:
        Configured VisionRouter instance
    """
    return VisionRouter()


# Global router instance for easy access
vision_router = create_vision_router()
