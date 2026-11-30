import requests

url = "http://127.0.0.1:5000/train_run"
payload = {"epochs": 15}

print("Training personal CRNN model... (this will take 2-5 minutes)")
try:
    response = requests.post(url, json=payload, timeout=300)
    print("Response:", response.json())
except Exception as e:
    print("Error:", e)