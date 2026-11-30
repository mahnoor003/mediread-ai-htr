import requests
response = requests.post("http://127.0.0.1:5000/force_retrain", json={"epochs": 20, "force": True})
print(response.json())