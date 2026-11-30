import requests
response = requests.post("http://127.0.0.1:5000/train_run", json={"epochs": 30})
print(response.json())