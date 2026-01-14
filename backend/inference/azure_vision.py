# backend/inference/azure_vision.py

from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from msrest.authentication import CognitiveServicesCredentials
import io

AZURE_ENDPOINT = "https://ai-auth-guardian.cognitiveservices.azure.com/"
AZURE_KEY = "PASTE_YOUR_KEY_HERE"   # rotate later

client = ComputerVisionClient(
    AZURE_ENDPOINT,
    CognitiveServicesCredentials(AZURE_KEY)
)

def analyze_with_azure(image_bytes):
    try:
        stream = io.BytesIO(image_bytes)

        analysis = client.analyze_image_in_stream(
            stream,
            visual_features=["Categories", "Description", "Objects"]
        )

        return {
            "caption": analysis.description.captions[0].text
            if analysis.description.captions else None,

            "tags": analysis.description.tags if analysis.description else [],

            "objects": [obj.object_property for obj in analysis.objects]
        }

    except Exception as e:
        return {
            "caption": None,
            "tags": [],
            "objects": [],
            "error": str(e)
        }
