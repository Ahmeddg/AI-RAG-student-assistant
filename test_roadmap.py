import requests
import json

url = "http://localhost:8000/generate_roadmap/"
data = {
    "topic": "Python for Data Science",
    "learning_style": "Visual",
    "difficulty": "beginner",
    "use_search": False
}

try:
    print(f"Sending request to {url}...")
    response = requests.post(url, json=data)
    print(f"Status Code: {response.status_code}")
    print("Response:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"Error: {e}")
