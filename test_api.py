import requests
import json

url = "http://127.0.0.1:8000/predict"

# Test a "Normal" Machine State
normal_data = {
  "Air_temperature": 298.1,
  "Process_temperature": 308.6,
  "Rotational_speed": 1551,
  "Torque": 42.8,
  "Tool_wear": 10,
  "Type_M": 1,
  "Type_H": 0
}

# Test a "Failure" Machine State (High wear, high speed)
failure_data = {
  "Air_temperature": 300.0,
  "Process_temperature": 310.0,
  "Rotational_speed": 2800,
  "Torque": 65.0,
  "Tool_wear": 240,
  "Type_M": 1,
  "Type_H": 0
}

print("--- Sending Normal Data ---")
response1 = requests.post(url, json=normal_data)
print(json.dumps(response1.json(), indent=2))

print("\n--- Sending Failure Data ---")
response2 = requests.post(url, json=failure_data)
print(json.dumps(response2.json(), indent=2))