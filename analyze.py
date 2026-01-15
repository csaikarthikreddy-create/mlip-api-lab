import json
import os
from typing import Any, Dict
from litellm import completion

# You can replace these with other models as needed but this is the one we suggest for this lab.
MODEL = "groq/llama-3.3-70b-versatile"

# Load API key from environment variable for security
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set. Please set it before running the application.")


def get_itinerary(destination: str) -> Dict[str, Any]:
    """
    Returns a JSON-like dict with keys:
      - destination
      - price_range
      - ideal_visit_times
      - top_attractions
    """
    # implement litellm call here to generate a structured travel itinerary for the given destination

    # See https://docs.litellm.ai/docs/ for reference.
    
    prompt = f"""Generate a travel itinerary for {destination}. 
Return a JSON object with the following structure:
{{
    "destination": "{destination}",
    "price_range": "budget/moderate/luxury",
    "ideal_visit_times": ["list", "of", "seasons", "or", "months"],
    "top_attractions": ["list", "of", "attractions"]
}}

Provide detailed information about {destination} in this exact JSON format."""

    try:
        response = completion(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            api_key=api_key,
            response_format={"type": "json_object"}
        )
        
        # Extract the content from the response
        content = response.choices[0].message.content
        
        # Parse the JSON response
        data = json.loads(content)
        
        # Validate that all required fields are present
        required_fields = ["destination", "price_range", "ideal_visit_times", "top_attractions"]
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field in response: {field}")
        
        # Validate data types
        if not isinstance(data.get("ideal_visit_times"), list):
            raise ValueError("ideal_visit_times must be a list")
        if not isinstance(data.get("top_attractions"), list):
            raise ValueError("top_attractions must be a list")
        
        return data
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response from LLM: {e}")
    except Exception as e:
        raise Exception(f"Error calling LLM: {e}")
