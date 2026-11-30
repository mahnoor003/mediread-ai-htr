from pymongo import MongoClient
from datetime import datetime
import random

# MongoDB connection
client = MongoClient("mongodb+srv://sarahqasim298_db_user:FOe5WOKGV75ga7hK@cluster0.suknytn.mongodb.net/?appName=Cluster0")

db = client["mediread"]
patients_col = db["patients"]

# Function to generate unique 6-digit token (ensures no duplicate in DB)
def generate_unique_token():
    while True:
        token = str(random.randint(100000, 999999))
        if not patients_col.find_one({"patient_token": token}):
            return token

# List of 20 patients (name, age, gender, phone optional)
patients_data = [
    {"name": "Fahad", "age": "23", "gender": "Male", "phone": ""},
    {"name": "Sara Khan", "age": "30", "gender": "Female", "phone": "03001234567"},
    {"name": "Usman Ali", "age": "45", "gender": "Male", "phone": "03011234568"},
    {"name": "Fatima Zahra", "age": "28", "gender": "Female", "phone": ""},
    {"name": "Omar Farooq", "age": "35", "gender": "Male", "phone": "03021234569"},
    {"name": "Zainab Bibi", "age": "19", "gender": "Female", "phone": "03031234570"},
    {"name": "Hamza Ahmed", "age": "50", "gender": "Male", "phone": ""},
    {"name": "Ayesha Noor", "age": "27", "gender": "Female", "phone": "03041234571"},
    {"name": "Bilal Zafar", "age": "33", "gender": "Male", "phone": "03051234572"},
    {"name": "Sadia Mirza", "age": "41", "gender": "Female", "phone": ""},
    {"name": "Taha Rizvi", "age": "22", "gender": "Male", "phone": "03061234573"},
    {"name": "Hira Tariq", "age": "29", "gender": "Female", "phone": "03071234574"},
    {"name": "Salman Shah", "age": "38", "gender": "Male", "phone": ""},
    {"name": "Iqra Sheikh", "age": "26", "gender": "Female", "phone": "03081234575"},
    {"name": "Nabeel Ahmed", "age": "55", "gender": "Male", "phone": "03091234576"},
    {"name": "Sana Javed", "age": "24", "gender": "Female", "phone": ""},
    {"name": "Raza Haider", "age": "47", "gender": "Male", "phone": "03101234577"},
    {"name": "Mehwish Aslam", "age": "32", "gender": "Female", "phone": "03111234578"},
    {"name": "Farhan Anwar", "age": "36", "gender": "Male", "phone": ""},
    {"name": "Nadia Khalid", "age": "42", "gender": "Female", "phone": "03121234579"}
]

# Insert each patient
for patient in patients_data:
    # Generate unique 6-digit token
    token = generate_unique_token()
    
    patient_doc = {
        "patient_token": token,
        "name": patient["name"],
        "age": patient["age"],
        "gender": patient["gender"],
        "phone": patient.get("phone", ""),
        "created_at": datetime.utcnow()
    }
    
    # Insert if email/name not already present (optional: check duplicate by name + age)
    existing = patients_col.find_one({"name": patient["name"], "age": patient["age"]})
    if existing:
        print(f"⚠️ Patient {patient['name']} (age {patient['age']}) already exists. Skipping.")
    else:
        patients_col.insert_one(patient_doc)
        print(f"✅ Inserted: {patient['name']} (Token: {token})")

print("\n🎉 All 20 patients processed.")