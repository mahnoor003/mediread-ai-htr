#!/usr/bin/env python3
"""
Medical HTR - Production Backend with Inventory, Patient & Visit Management
- Role-based dashboards (doctor, pharmacist, admin)
- Prescription storage with unique token & visit linking
- Full handwriting recognition (CNN)
- Medicine inventory management
- Smart frequency parsing
- Medicine uniqueness enforced in application code (name + dosage + unit)
"""

from flask import Flask, request, jsonify, send_file, session
from flask_cors import CORS
from functools import wraps
import bcrypt
import os
import json
import re
import numpy as np
import cv2
import random
import math
import copy
from datetime import datetime, timedelta
from PIL import Image, ImageDraw
from io import BytesIO
import pymongo
from bson.objectid import ObjectId
from rapidfuzz import process, fuzz
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from bson import ObjectId
import json
import logging

class JSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        return super().default(obj)

# ---------------------------
# Flask app & config
# ---------------------------
app = Flask(__name__)
app.json_encoder = JSONEncoder
app.secret_key = os.environ.get('SECRET_KEY', 'change-this-in-production')
CORS(app, supports_credentials=True, origins=["http://127.0.0.1:5000", "http://localhost:5000"])

MONGO_URI = os.environ.get('MONGO_URI', 'mongodb+srv://sarahqasim298_db_user:FOe5WOKGV75ga7hK@cluster0.suknytn.mongodb.net/?appName=Cluster0')
client = pymongo.MongoClient(MONGO_URI)
db = client['mediread']

users_col = db['users']
prescriptions_col = db['prescriptions']
inventory_col = db['inventorydb']
patients_col = db['patients']
visits_col = db['visits']

# ---------------------------
# MongoDB indexes (no composite unique index on inventory – enforced in code)
# ---------------------------
try:
    existing_indexes = prescriptions_col.index_information()
    if 'token_1' in existing_indexes and not existing_indexes['token_1'].get('unique', False):
        prescriptions_col.drop_index('token_1')
    prescriptions_col.create_index('token', unique=True, name='token_unique')
except pymongo.errors.OperationFailure as e:
    print(f"Index creation warning for prescriptions: {e}")

try:
    existing_visits_indexes = visits_col.index_information()
    if 'token_1' in existing_visits_indexes:
        visits_col.drop_index('token_1')
    visits_col.create_index('token', unique=True, name='token_unique_visits')
except pymongo.errors.OperationFailure as e:
    print(f"Index creation warning for visits: {e}")

prescriptions_col.create_index('patient_name')
inventory_col.create_index('name')
patients_col.create_index('name')
patients_col.create_index('phone')
patients_col.create_index('patient_token')
visits_col.create_index('patient_id')
visits_col.create_index('doctor_id')

# ---------------------------
# Helper functions (unchanged)
# ---------------------------


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

def role_required(allowed_roles):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                return jsonify({"error": "Unauthorized"}), 401
            user = users_col.find_one({'_id': ObjectId(session['user_id'])})
            if not user or user['role'] not in allowed_roles:
                return jsonify({"error": "Forbidden"}), 403
            return f(*args, **kwargs)
        return decorated
    return decorator

def generate_patient_token():
    return generate_unique_token(patients_col, token_field='patient_token')

def generate_unique_token(collection, token_field='token'):
    while True:
        token = str(random.randint(100000, 999999))
        if not collection.find_one({token_field: token}):
            return token

def parse_frequency_and_duration(medicine):
    frequency_str = medicine.get('frequency', '')
    duration_str = medicine.get('duration', '5 days')
    freq_num = 1

    if 'x' in frequency_str.lower():
        match = re.search(r'(\d+)\s*x\s*daily', frequency_str, re.I)
        if match:
            freq_num = int(match.group(1))
    elif '+' in frequency_str:
        parts = frequency_str.split('+')
        freq_num = sum(1 for p in parts if int(p) > 0)
    elif 'once' in frequency_str.lower():
        freq_num = 1
    elif 'twice' in frequency_str.lower():
        freq_num = 2
    elif 'thrice' in frequency_str.lower() or 'three times' in frequency_str.lower():
        freq_num = 3

    duration_days = 5
    day_match = re.search(r'(\d+)\s*days?', duration_str, re.I)
    if day_match:
        duration_days = int(day_match.group(1))
    else:
        week_match = re.search(r'(\d+)\s*weeks?', duration_str, re.I)
        if week_match:
            duration_days = int(week_match.group(1)) * 7
        else:
            parts = duration_str.split()
            for p in parts:
                if p.isdigit():
                    duration_days = int(p)
                    break
    return freq_num, duration_days

def find_alternative_medicines(name, dosage, required_quantity):
    norm_dosage = re.sub(r'\s+', '', dosage).lower()
    exact_matches = list(inventory_col.find({
        "name": {"$regex": f"^{re.escape(name)}$", "$options": "i"},
        "dosage": {"$regex": f"^{re.escape(dosage)}$", "$options": "i"}
    }))
    if not exact_matches:
        all_names = [item['name'] for item in inventory_col.find({}, {'name': 1})]
        best_match = process.extractOne(name, all_names, scorer=fuzz.token_sort_ratio, score_cutoff=70)
        if best_match:
            fuzzy_name = best_match[0]
            exact_matches = list(inventory_col.find({
                "name": {"$regex": f"^{re.escape(fuzzy_name)}$", "$options": "i"},
                "dosage": {"$regex": f"^{re.escape(dosage)}$", "$options": "i"}
            }))
    alternatives = []
    for item in exact_matches:
        stock = item.get('stock_quantity', 0)
        if stock >= required_quantity:
            alternatives.append(item['name'])
    alternatives = list(set(alternatives))
    if name in alternatives:
        alternatives.remove(name)
    return alternatives[:5]

def normalize_unit(unit):
    """Convert unit string to a standard form for matching."""
    if not unit:
        return ""
    unit_lower = unit.lower().strip()
    # Remove parentheses and anything inside
    unit_lower = re.sub(r'\([^)]*\)', '', unit_lower).strip()
    # Map common abbreviations
    mapping = {
        'syr': 'syrup',
        'syrup': 'syrup',
        'suspension': 'syrup',
        'tab': 'tablet',
        'tablet': 'tablet',
        'cap': 'capsule',
        'capsule': 'capsule',
        'ml': 'ml',
        'mg': 'mg',
        'g': 'g',
        'mcg': 'mcg',
    }
    for abbr, full in mapping.items():
        if unit_lower == abbr or unit_lower.startswith(abbr):
            return full
    return unit_lower

# ---------------------------
# Authentication routes (unchanged)
# ---------------------------
@app.route('/api/signup', methods=['POST'])
def signup():
    data = request.json
    name = data.get('name', '').strip()
    email = data.get('email', '').strip().lower()
    password = data.get('password', '')
    role = data.get('role', '')

    if not name or not email or not password or role not in ['doctor', 'pharmacist', 'admin']:
        return jsonify({"error": "Invalid input"}), 400

    if users_col.find_one({"email": email}):
        return jsonify({"error": "Email already exists"}), 409

    hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    user_id = users_col.insert_one({
        "name": name,
        "email": email,
        "password_hash": hashed,
        "role": role,
        "created_at": datetime.utcnow()
    }).inserted_id
    return jsonify({"message": "User created", "user_id": str(user_id)}), 201

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    email = data.get('email', '').strip().lower()
    password = data.get('password', '')

    user = users_col.find_one({"email": email})
    if not user or not bcrypt.checkpw(password.encode('utf-8'), user['password_hash']):
        return jsonify({"error": "Invalid credentials"}), 401

    session['user_id'] = str(user['_id'])
    session['role'] = user['role']
    session['name'] = user['name']
    return jsonify({"message": "Login successful", "role": user['role'], "name": user['name']})

@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({"message": "Logged out"})

@app.route('/api/me', methods=['GET', 'PUT', 'DELETE'])
@login_required
def manage_account():
    user_id = ObjectId(session['user_id'])
    if request.method == 'GET':
        user = users_col.find_one({'_id': user_id}, {'password_hash': 0})
        return jsonify({'id': str(user['_id']), 'name': user['name'], 'email': user['email'], 'role': user['role']})
    elif request.method == 'PUT':
        data = request.json
        update_fields = {}
        if 'name' in data: update_fields['name'] = data['name'].strip()
        if 'email' in data: update_fields['email'] = data['email'].strip().lower()
        if 'password' in data and data['password']:
            update_fields['password_hash'] = bcrypt.hashpw(data['password'].encode('utf-8'), bcrypt.gensalt())
        users_col.update_one({'_id': user_id}, {'$set': update_fields})
        return jsonify({'message': 'Updated'})
    elif request.method == 'DELETE':
        users_col.delete_one({'_id': user_id})
        prescriptions_col.delete_many({'doctor_id': user_id})
        visits_col.delete_many({'doctor_id': user_id})
        session.clear()
        return jsonify({'message': 'Account deleted'})

@app.route('/api/admin/users/<user_id>', methods=['PUT'])
@login_required
@role_required(['admin'])
def admin_edit_user(user_id):
    data = request.json
    update = {}
    if 'name' in data: update['name'] = data['name']
    if 'email' in data: update['email'] = data['email'].lower()
    if 'role' in data: update['role'] = data['role']
    users_col.update_one({'_id': ObjectId(user_id)}, {'$set': update})
    return jsonify({'message': 'User updated'})

# ---------------------------
# PATIENT MANAGEMENT (unchanged)
# ---------------------------
@app.route('/api/patients', methods=['POST'])
@login_required
@role_required(['doctor', 'admin'])
def register_patient():
    data = request.json
    name = data.get('name', '').strip()
    age = data.get('age', '')
    gender = data.get('gender', '')
    phone = data.get('phone', '')
    if not name:
        return jsonify({"error": "Name required"}), 400

    patient_token = generate_patient_token()
    patient = {
        "patient_token": patient_token,
        "name": name,
        "age": age,
        "gender": gender,
        "phone": phone,
        "created_at": datetime.utcnow()
    }
    result = patients_col.insert_one(patient)
    return jsonify({
        "patient_id": str(result.inserted_id),
        "patient_token": patient_token,
        "name": name,
        "age": age,
        "gender": gender
    }), 201

@app.route('/api/patients', methods=['GET'])
@login_required
@role_required(['admin', 'doctor'])
def get_all_patients():
    patients = list(patients_col.find({}, {
        '_id': 1, 'patient_token': 1, 'name': 1, 'age': 1,
        'gender': 1, 'phone': 1, 'created_at': 1
    }))
    for p in patients:
        p['_id'] = str(p['_id'])
    return jsonify(patients)

@app.route('/api/patients/search', methods=['GET'])
@login_required
def search_patients():
    q = request.args.get('q', '').strip()
    if not q:
        return jsonify([])

    if q.isdigit() and len(q) == 6:
        patient = patients_col.find_one({"patient_token": q})
        if patient:
            return jsonify([{
                "patient_id": str(patient['_id']),
                "name": patient['name'],
                "age": patient['age'],
                "gender": patient['gender'],
                "source": "patient_token",
                "token": q
            }])
        visit = visits_col.find_one({"token": q})
        if visit:
            patient = patients_col.find_one({"_id": visit['patient_id']})
            if patient:
                return jsonify([{
                    "patient_id": str(patient['_id']),
                    "name": patient['name'],
                    "age": patient['age'],
                    "gender": patient['gender'],
                    "source": "visit_token",
                    "token": q
                }])

    regex = re.compile(q, re.IGNORECASE)
    patients = list(patients_col.find({"name": regex}).limit(10))
    result = []
    for p in patients:
        result.append({
            "patient_id": str(p['_id']),
            "name": p['name'],
            "age": p['age'],
            "gender": p['gender'],
            "source": "name"
        })
    return jsonify(result)

# ---------------------------
# VISIT MANAGEMENT (unchanged)
# ---------------------------
@app.route('/api/visits', methods=['POST'])
@login_required
@role_required(['doctor'])
def create_visit():
    data = request.json
    patient_id = data.get('patient_id')
    if not patient_id:
        return jsonify({"error": "patient_id required"}), 400
    try:
        patient_obj_id = ObjectId(patient_id)
    except:
        return jsonify({"error": "Invalid patient_id"}), 400
    patient = patients_col.find_one({"_id": patient_obj_id})
    if not patient:
        return jsonify({"error": "Patient not found"}), 404

    token = generate_unique_token(visits_col)
    visit = {
        "token": token,
        "patient_id": patient_obj_id,
        "doctor_id": ObjectId(session['user_id']),
        "date": datetime.utcnow(),
        "status": "active",
        "created_at": datetime.utcnow()
    }
    visits_col.insert_one(visit)
    return jsonify({"token": token, "patient": {"name": patient['name'], "age": patient['age'], "gender": patient['gender']}})

# ---------------------------
# PRESCRIPTION ENDPOINTS (unchanged)
# ---------------------------
@app.route('/api/prescriptions', methods=['POST'])
@login_required
@role_required(['doctor'])
def create_prescription():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Invalid or missing JSON payload"}), 400

        medicines = data.get('medicines', [])
        patient_id = data.get('patient_id')
        patient_info = data.get('patient', {})
        patient_name = patient_info.get('name', '')
        patient_age = patient_info.get('age', '')
        patient_gender = patient_info.get('gender', '')
        doctor_name = data.get('doctor', session.get('name', 'Dr. Unknown'))

        if not medicines:
            return jsonify({"error": "At least one medicine is required"}), 400

        if patient_id:
            try:
                pat = patients_col.find_one({"_id": ObjectId(patient_id)})
                if not pat:
                    return jsonify({"error": "Patient not found"}), 404
                patient_name = pat.get('name', patient_name)
                patient_age = pat.get('age', patient_age)
                patient_gender = pat.get('gender', patient_gender)
                patient_id = str(pat['_id'])
            except:
                return jsonify({"error": "Invalid patient ID format"}), 400
        else:
            if not patient_name:
                return jsonify({"error": "Patient name is required when creating a new patient"}), 400
            new_pat = {
                "patient_token": generate_patient_token(),
                "name": patient_name,
                "age": patient_age,
                "gender": patient_gender,
                "created_at": datetime.utcnow()
            }
            pat_result = patients_col.insert_one(new_pat)
            patient_id = str(pat_result.inserted_id)

        token = generate_unique_token(prescriptions_col)
        while visits_col.find_one({"token": token}):
            token = generate_unique_token(prescriptions_col)

        visit = {
            "token": token,
            "patient_id": ObjectId(patient_id),
            "doctor_id": ObjectId(session['user_id']),
            "date": datetime.utcnow(),
            "status": "active",
            "prescription_token": token
        }
        visit_result = visits_col.insert_one(visit)

        prescription = {
            "token": token,
            "doctor_id": ObjectId(session['user_id']),
            "doctor_name": doctor_name,
            "patient_id": ObjectId(patient_id),
            "patient_name": patient_name,
            "patient_age": patient_age,
            "patient_gender": patient_gender,
            "medicines": medicines,
            "created_at": datetime.utcnow(),
            "status": "active",
            "visit_id": visit_result.inserted_id
        }
        pres_result = prescriptions_col.insert_one(prescription)

        return jsonify({
            "token": token,
            "prescription_id": str(pres_result.inserted_id),
            "visit_id": str(visit_result.inserted_id),
            "patient_id": patient_id
        }), 201

    except Exception as e:
        logging.error(f"Error creating prescription: {str(e)}")
        return jsonify({"error": "Internal server error", "details": str(e)}), 500

@app.route('/api/prescriptions/doctor', methods=['GET'])
@login_required
@role_required(['doctor'])
def get_doctor_prescriptions():
    pres = list(prescriptions_col.find({"doctor_id": ObjectId(session['user_id'])}).sort("created_at", -1))
    for p in pres:
        p['_id'] = str(p['_id'])
        p['doctor_id'] = str(p['doctor_id'])
        if 'patient_id' in p:
            p['patient_id'] = str(p['patient_id'])
        if 'visit_id' in p:
            p['visit_id'] = str(p['visit_id'])
    return jsonify(pres)

@app.route('/api/prescriptions/search', methods=['GET'])
@login_required
@role_required(['pharmacist'])
def search_prescription():
    query = request.args.get('q', '').strip()
    if not query:
        return jsonify({"error": "Search term required"}), 400

    prescription = prescriptions_col.find_one({"token": query})
    if prescription:
        results = [prescription]
    else:
        results = list(prescriptions_col.find(
            {"patient_name": {"$regex": query, "$options": "i"}}
        ).sort("created_at", -1))

    def convert_objectids(obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: convert_objectids(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_objectids(item) for item in obj]
        else:
            return obj

    results = convert_objectids(results)
    return jsonify(results)

# ---------------------------
# Admin endpoints (unchanged)
# ---------------------------
@app.route('/api/admin/stats', methods=['GET'])
@login_required
@role_required(['admin'])
def admin_stats():
    total_prescriptions = prescriptions_col.count_documents({})
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    today_prescriptions = prescriptions_col.count_documents({"created_at": {"$gte": today}})
    doctors = users_col.count_documents({"role": "doctor"})
    pharmacists = users_col.count_documents({"role": "pharmacist"})

    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    pipeline = [
        {"$match": {"created_at": {"$gte": seven_days_ago}}},
        {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "count": {"$sum": 1}}},
        {"$sort": {"_id": 1}}
    ]
    daily_counts = list(prescriptions_col.aggregate(pipeline))
    return jsonify({
        "total_prescriptions": total_prescriptions,
        "today_prescriptions": today_prescriptions,
        "doctors": doctors,
        "pharmacists": pharmacists,
        "daily_prescriptions": daily_counts
    })

@app.route('/api/admin/users', methods=['GET'])
@login_required
@role_required(['admin'])
def list_users():
    users = list(users_col.find({}, {"password_hash": 0}))
    for u in users:
        u['_id'] = str(u['_id'])
    return jsonify(users)

@app.route('/api/admin/users/<user_id>', methods=['DELETE'])
@login_required
@role_required(['admin'])
def delete_user(user_id):
    result = users_col.delete_one({"_id": ObjectId(user_id)})
    if result.deleted_count:
        return jsonify({"message": "User deleted"})
    return jsonify({"error": "User not found"}), 404

@app.route('/api/admin/prescriptions', methods=['GET'])
@login_required
@role_required(['admin'])
def admin_get_all_prescriptions():
    limit = request.args.get('limit', 50, type=int)
    pres = list(prescriptions_col.find({}).sort("created_at", -1).limit(limit))
    for p in pres:
        p['_id'] = str(p['_id'])
        if 'doctor_id' in p:
            p['doctor_id'] = str(p['doctor_id'])
        if 'patient_id' in p:
            p['patient_id'] = str(p['patient_id'])
        if 'visit_id' in p:
            p['visit_id'] = str(p['visit_id'])
    return jsonify(pres)

@app.route('/api/admin/top-medicines', methods=['GET'])
@login_required
@role_required(['admin'])
def admin_top_medicines():
    pipeline = [
        {"$unwind": "$medicines"},
        {"$group": {"_id": "$medicines.name", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 5}
    ]
    result = list(prescriptions_col.aggregate(pipeline))
    return jsonify([{"name": item["_id"], "count": item["count"]} for item in result])

# ------------------------------------------------------------------
# Pharmacist & inventory routes (with uniqueness enforced in code)
# ------------------------------------------------------------------
@app.route('/api/pharmacist/stats', methods=['GET'])
@login_required
@role_required(['pharmacist'])
def pharmacist_stats():
    today = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
    today_prescriptions = prescriptions_col.count_documents({"created_at": {"$gte": today}})
    total_prescriptions = prescriptions_col.count_documents({})
    total_dispensed = prescriptions_col.count_documents({"status": "dispensed"})
    unique_patients = len(prescriptions_col.distinct("patient_name"))

    # Daily prescription trends (last 7 days)
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    pipeline = [
        {"$match": {"created_at": {"$gte": seven_days_ago}}},
        {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "count": {"$sum": 1}}},
        {"$sort": {"_id": 1}}
    ]
    daily_counts = list(prescriptions_col.aggregate(pipeline))

    # ---- NEW: Top prescribed medicines from DISPENSED prescriptions ----
    top_meds_pipeline = [
        {"$match": {"status": "dispensed"}},          # Only count dispensed prescriptions
        {"$unwind": "$medicines"},                    # Flatten the medicines array
        {"$group": {"_id": "$medicines.name", "count": {"$sum": 1}}},  # Count occurrences per medicine name
        {"$sort": {"count": -1}},                     # Descending order
        {"$limit": 5}                                 # Top 5
    ]
    top_medicines = list(prescriptions_col.aggregate(top_meds_pipeline))
    # Format the output
    top_medicines = [{"name": item["_id"], "count": item["count"]} for item in top_medicines]

    # If there are no dispensed prescriptions yet, return an empty list (chart will show nothing)
    # (Optional: uncomment the next lines if you want a fallback message)
    # if not top_medicines:
    #     top_medicines = [{"name": "No data yet", "count": 0}]

    # Recent dispensed activity
    recent_dispensed = list(prescriptions_col.find({"status": "dispensed"}).sort("dispensed_at", -1).limit(5))

    # Recursively convert ObjectId to string for JSON serialization
    def convert_objectids(obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: convert_objectids(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_objectids(item) for item in obj]
        else:
            return obj

    recent_dispensed = convert_objectids(recent_dispensed)

    # Low stock count
    low_stock_threshold = 50
    low_stock_count = inventory_col.count_documents({"stock_quantity": {"$lt": low_stock_threshold}})

    return jsonify({
        "today_prescriptions": today_prescriptions,
        "total_prescriptions": total_prescriptions,
        "total_dispensed": total_dispensed,
        "unique_patients": unique_patients,
        "daily_counts": daily_counts,
        "top_medicines": top_medicines,       # Now dynamic from real data
        "recent_dispensed": recent_dispensed,
        "low_stock_count": low_stock_count
    })

@app.route('/api/prescriptions/dispense', methods=['POST'])
@login_required
@role_required(['pharmacist'])
def mark_dispensed():
    data = request.get_json()
    if not data:
        return jsonify({"error": "Invalid or missing JSON"}), 400

    prescription_id = data.get('prescription_id')
    if not prescription_id:
        return jsonify({"error": "Missing prescription_id"}), 400

    try:
        obj_id = ObjectId(prescription_id)
    except:
        return jsonify({"error": "Invalid prescription ID format"}), 400

    prescription = prescriptions_col.find_one({"_id": obj_id})
    if not prescription:
        return jsonify({"error": "Prescription not found"}), 404
    if prescription.get('status') == 'dispensed':
        return jsonify({"error": "Already dispensed"}), 400

    for med in prescription.get('medicines', []):
        name = med.get('name', '').strip()
        dosage = med.get('dosage', '').strip()
        unit = med.get('unit', '').strip()
        if not name:
            continue

        freq_num, duration_days = parse_frequency_and_duration(med)
        total_required = freq_num * duration_days

        # Normalize dosage (ignore spaces)
        dosage_pattern = re.sub(r'\s+', r'\\s*', re.escape(dosage))
        # Normalize unit using helper
        normalized_unit = normalize_unit(unit)

        # Also normalize unit when stored in inventory (we'll match normalized)
        # We'll fetch all possible inventory items that match name and dosage,
        # then pick one with matching normalized unit.
        candidates = list(inventory_col.find({
            "name": {"$regex": f"^{re.escape(name)}$", "$options": "i"},
            "dosage": {"$regex": f"^{dosage_pattern}$", "$options": "i"},
        }))

        inv_item = None
        for candidate in candidates:
            if normalize_unit(candidate.get('unit', '')) == normalized_unit:
                inv_item = candidate
                break

        if not inv_item:
            print(f"⚠️ No inventory found for {name} | dosage: {dosage} | unit: {unit} (normalized: {normalized_unit})")
            continue

        new_stock = inv_item['stock_quantity'] - total_required
        if new_stock < 0:
            new_stock = 0
        inventory_col.update_one({"_id": inv_item['_id']}, {"$set": {"stock_quantity": new_stock}})

    result = prescriptions_col.update_one(
        {"_id": obj_id},
        {"$set": {"status": "dispensed", "dispensed_at": datetime.utcnow()}}
    )

    if result.modified_count:
        return jsonify({"success": True, "message": "Prescription marked as dispensed"}), 200
    else:
        return jsonify({"error": "Failed to update prescription status"}), 500

@app.route('/api/prescriptions/dispensed', methods=['GET'])
@login_required
@role_required(['pharmacist'])
def get_dispensed():
    prescriptions = list(prescriptions_col.find({"status": "dispensed"}).sort("dispensed_at", -1))
    def convert_objectids(obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        elif isinstance(obj, dict):
            return {k: convert_objectids(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_objectids(item) for item in obj]
        else:
            return obj
    prescriptions = convert_objectids(prescriptions)
    return jsonify(prescriptions)

@app.route('/api/inventory', methods=['GET'])
@login_required
@role_required(['pharmacist', 'admin'])
def get_inventory():
    items = list(inventory_col.find({}).sort("name", 1))
    for i in items:
        i['_id'] = str(i['_id'])
    return jsonify(items)

@app.route('/api/inventory', methods=['POST'])
@login_required
@role_required(['pharmacist'])
def add_inventory_item():
    data = request.json
    name = data.get('name', '').strip()
    dosage = data.get('dosage', '')
    stock_quantity = int(data.get('stock_quantity', 0))
    unit = data.get('unit', 'tablet')
    low_stock_threshold = int(data.get('low_stock_threshold', 50))
    alternatives = data.get('alternatives', [])

    if not name:
        return jsonify({"error": "Name required"}), 400

    # Check for existing medicine with same name, dosage AND unit
    existing = inventory_col.find_one({
        "name": {"$regex": f"^{re.escape(name)}$", "$options": "i"},
        "dosage": dosage,
        "unit": unit
    })
    if existing:
        return jsonify({"error": f"Medicine '{name}' with dosage '{dosage}' and unit '{unit}' already exists"}), 409

    item = {
        "name": name,
        "dosage": dosage,
        "stock_quantity": stock_quantity,
        "unit": unit,
        "low_stock_threshold": low_stock_threshold,
        "alternatives": alternatives,
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow()
    }
    result = inventory_col.insert_one(item)
    return jsonify({"success": True, "id": str(result.inserted_id)}), 201

@app.route('/api/inventory/<item_id>', methods=['PUT'])
@login_required
@role_required(['pharmacist'])
def update_inventory_item(item_id):
    try:
        obj_id = ObjectId(item_id)
    except:
        return jsonify({"error": "Invalid ID"}), 400

    data = request.json

    # Prevent name+dosage+unit duplication with another item
    if 'name' in data or 'dosage' in data or 'unit' in data:
        new_name = data.get('name', '').strip()
        new_dosage = data.get('dosage', '')
        new_unit = data.get('unit', '')

        current_item = inventory_col.find_one({"_id": obj_id})
        if not current_item:
            return jsonify({"error": "Item not found"}), 404

        final_name = new_name if new_name else current_item['name']
        final_dosage = new_dosage if 'dosage' in data else current_item.get('dosage', '')
        final_unit = new_unit if 'unit' in data else current_item.get('unit', '')

        conflict = inventory_col.find_one({
            "name": {"$regex": f"^{re.escape(final_name)}$", "$options": "i"},
            "dosage": final_dosage,
            "unit": final_unit,
            "_id": {"$ne": obj_id}
        })
        if conflict:
            return jsonify({"error": f"Another medicine already exists with name '{final_name}', dosage '{final_dosage}', unit '{final_unit}'"}), 409

    update_fields = {}
    allowed_fields = ['name', 'dosage', 'stock_quantity', 'unit', 'low_stock_threshold', 'alternatives']
    for field in allowed_fields:
        if field in data:
            if field in ['stock_quantity', 'low_stock_threshold']:
                update_fields[field] = int(data[field])
            else:
                update_fields[field] = data[field]
    if update_fields:
        update_fields['updated_at'] = datetime.utcnow()
        inventory_col.update_one({"_id": obj_id}, {"$set": update_fields})
    return jsonify({"success": True})

@app.route('/api/inventory/<item_id>', methods=['DELETE'])
@login_required
@role_required(['pharmacist'])
def delete_inventory_item(item_id):
    try:
        obj_id = ObjectId(item_id)
    except:
        return jsonify({"error": "Invalid ID"}), 400
    inventory_col.delete_one({"_id": obj_id})
    return jsonify({"success": True})

@app.route('/api/inventory/check', methods=['POST'])
@login_required
def check_inventory():
    data = request.json
    medicine_name = data.get('name', '').strip().lower()
    dosage = data.get('dosage', '').strip()
    unit = data.get('unit', '').strip()
    frequency_str = data.get('frequency', '')
    duration_days = int(data.get('duration_days', 5))

    freq_num, _ = parse_frequency_and_duration({"frequency": frequency_str, "duration": f"{duration_days} days"})
    required = freq_num * duration_days

    # Normalize dosage and unit
    dosage_pattern = re.sub(r'\s+', r'\\s*', re.escape(dosage))
    normalized_unit = normalize_unit(unit)

    # Find all candidates with same name + dosage (space‑insensitive)
    candidates = list(inventory_col.find({
        "name": {"$regex": f"^{re.escape(medicine_name)}$", "$options": "i"},
        "dosage": {"$regex": f"^{dosage_pattern}$", "$options": "i"},
    }))

    inv_item = None
    for candidate in candidates:
        if normalize_unit(candidate.get('unit', '')) == normalized_unit:
            inv_item = candidate
            break

    if not inv_item:
        # Try fuzzy name match
        all_names = [i['name'] for i in inventory_col.find({}, {"name": 1})]
        close = process.extractOne(medicine_name, all_names, scorer=fuzz.token_sort_ratio, score_cutoff=70)
        if close:
            fuzzy_name = close[0]
            candidates = list(inventory_col.find({
                "name": {"$regex": f"^{re.escape(fuzzy_name)}$", "$options": "i"},
                "dosage": {"$regex": f"^{dosage_pattern}$", "$options": "i"},
            }))
            for candidate in candidates:
                if normalize_unit(candidate.get('unit', '')) == normalized_unit:
                    inv_item = candidate
                    break

    if not inv_item:
        suggestions = []
        same_name_items = list(inventory_col.find({"name": {"$regex": f"^{re.escape(medicine_name)}$", "$options": "i"}}))
        if same_name_items:
            suggestions = [f"{item['name']} {item['dosage']} ({item['unit']})" for item in same_name_items]
        else:
            all_names = [i['name'] for i in inventory_col.find({}, {"name": 1})]
            close = process.extractOne(medicine_name, all_names, scorer=fuzz.token_sort_ratio, score_cutoff=70)
            if close:
                suggestions = [close[0]]
        return jsonify({
            "available": False,
            "stock": 0,
            "required": required,
            "suggestions": suggestions,
            "error": f"Medicine '{medicine_name}' with dosage '{dosage}' and unit '{unit}' not found in inventory"
        })

    stock = inv_item.get('stock_quantity', 0)
    if stock >= required:
        return jsonify({
            "available": True,
            "stock": stock,
            "required": required
        })
    else:
        pre_defined = inv_item.get('alternatives', [])
        dynamic_alts = find_alternative_medicines(medicine_name, dosage, required)
        all_suggestions = list(set(pre_defined + dynamic_alts))
        return jsonify({
            "available": False,
            "stock": stock,
            "required": required,
            "suggestions": all_suggestions
        })

# ------------------------------------------------------------
# HANDWRITING RECOGNITION (unchanged)
# ------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

EASYOCR_AVAILABLE = False
reader = None
try:
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    EASYOCR_AVAILABLE = True
except: pass

TROCR_AVAILABLE = False
trocr_processor = None
trocr_model = None
try:
    model_name = "microsoft/trocr-small-handwritten"
    trocr_processor = TrOCRProcessor.from_pretrained(model_name)
    trocr_model = VisionEncoderDecoderModel.from_pretrained(model_name)
    trocr_model.to(device)
    trocr_model.eval()
    TROCR_AVAILABLE = True
except: pass

COMMON_MEDICINES = [
    "panadol 500mg 3x daily", "panadol 250mg 3x daily", "paracetamol 500mg 3x daily",
    "brufen 400mg 3x daily", "ibuprofen 400mg 3x daily",
    "aspirin 75mg 1x daily", "diclofenac 50mg 2x daily",
    "naproxen 250mg 2x daily", "amoxicillin 500mg 3x daily",
    "amoxil 500mg 3x daily", "azithromycin 500mg 1x daily",
    "zithromax 500mg 1x daily", "ciprofloxacin 500mg 2x daily",
    "flagyl 400mg 3x daily", "metronidazole 400mg 3x daily",
    "doxycycline 100mg 2x daily", "clarithromycin 500mg 2x daily",
    "cetirizine 10mg 1x daily", "loratadine 10mg 1x daily",
    "fexofenadine 120mg 1x daily", "promethazine 25mg 1x nightly",
    "dextromethorphan 15mg 3x daily", "ambroxol 30mg 3x daily",
    "bromhexine 8mg 3x daily", "pulmonol 100mg 3x daily",
    "salbutamol inhaler 2 puffs 4x daily", "ipratropium inhaler 2 puffs 4x daily",
    "montelukast 10mg 1x nightly", "glucophage 500mg 2x daily",
    "metformin 500mg 2x daily", "metformin 850mg 2x daily",
    "gliclazide 80mg 2x daily", "amlodipine 5mg 1x daily",
    "losartan 50mg 1x daily", "enalapril 5mg 2x daily",
    "atorvastatin 10mg 1x nightly", "simvastatin 20mg 1x nightly",
    "furosemide 40mg 1x daily", "risek 20mg 1x daily",
    "omeprazole 20mg 1x daily", "pantoprazole 40mg 1x daily",
    "ranitidine 150mg 2x daily", "domperidone 10mg 3x daily",
    "metoclopramide 10mg 3x daily", "lactulose 15ml 2x daily",
    "bisacodyl 5mg 1x daily", "multivitamin 1x daily",
    "folic acid 5mg 1x daily", "vitamin B12 1000mcg 1x daily",
    "calcium 500mg 2x daily", "vitamin D 1000IU 1x daily",
    "zinc 50mg 1x daily", "vitamin C 500mg 1x daily",
    "hydrocortisone cream apply 2x daily", "clotrimazole cream apply 2x daily",
    "cough syrup 10ml 3x daily",
]

MEDICINE_ENTRIES = []
for entry in COMMON_MEDICINES:
    parts = entry.split()
    name = parts[0]
    dosage = ""
    frequency = ""
    for p in parts[1:]:
        if re.search(r'\d+(?:\.\d+)?\s*(mg|g|mcg|ml|units?)', p, re.I):
            dosage = p
        elif re.search(r'\d+x?\s*(daily|day|nightly|week)|once|twice|three times|single dose', p, re.I):
            frequency = p
    MEDICINE_ENTRIES.append({"full_text": entry, "name": name, "dosage": dosage, "frequency": frequency})
MEDICINE_NAMES = [entry["name"] for entry in MEDICINE_ENTRIES]

class MedicalCorrector:
    def __init__(self):
        self.medicine_names = MEDICINE_NAMES
        self.medicine_entries = {entry["name"]: entry for entry in MEDICINE_ENTRIES}
    def correct_sentence(self, sentence):
        if not sentence:
            return "", None
        words = re.findall(r'\b[a-zA-Z]+(?:[-\s][a-zA-Z]+)*\b', sentence)
        if not words:
            return sentence, None
        best_match, best_entry, best_score = None, None, 0
        for w in words:
            match = process.extractOne(w, self.medicine_names, scorer=fuzz.token_sort_ratio, score_cutoff=70)
            if match and match[1] > best_score:
                best_score = match[1]
                best_match = match[0]
                best_entry = self.medicine_entries[best_match]
        if best_entry:
            corrected = re.sub(r'\b' + re.escape(words[0]) + r'\b', best_match, sentence, flags=re.I)
            return corrected, best_entry
        return sentence, None

corrector = MedicalCorrector()

class StrokeAugmenter:
    @staticmethod
    def scale(strokes, sx=1.0, sy=1.0):
        return [[[x*sx, y*sy] for x,y in stroke] for stroke in strokes]
    @staticmethod
    def rotate(strokes, angle_deg):
        rad = math.radians(angle_deg)
        cos, sin = math.cos(rad), math.sin(rad)
        all_pts = [pt for s in strokes for pt in s]
        if not all_pts: return strokes
        cx = sum(p[0] for p in all_pts)/len(all_pts)
        cy = sum(p[1] for p in all_pts)/len(all_pts)
        new = []
        for stroke in strokes:
            new_stroke = []
            for x,y in stroke:
                dx, dy = x-cx, y-cy
                nx = cx + dx*cos - dy*sin
                ny = cy + dx*sin + dy*cos
                new_stroke.append([nx, ny])
            new.append(new_stroke)
        return new
    @staticmethod
    def translate(strokes, dx, dy):
        return [[[x+dx, y+dy] for x,y in stroke] for stroke in strokes]
    @staticmethod
    def shear(strokes, shx=0.0, shy=0.0):
        return [[[x + y*shx, y + x*shy] for x,y in stroke] for stroke in strokes]
    @staticmethod
    def add_noise(strokes, noise_level=2.0):
        return [[[x+random.gauss(0,noise_level), y+random.gauss(0,noise_level)] for x,y in stroke] for stroke in strokes]
    @staticmethod
    def jitter(strokes, max_jitter=1.5):
        return [[[x+random.uniform(-max_jitter,max_jitter), y+random.uniform(-max_jitter,max_jitter)] for x,y in stroke] for stroke in strokes]
    @staticmethod
    def augment_sample(strokes, label, num_variants=4):
        variants = []
        for _ in range(num_variants):
            new_strokes = copy.deepcopy(strokes)
            if random.random() > 0.5:
                f = random.uniform(0.85, 1.15)
                new_strokes = StrokeAugmenter.scale(new_strokes, f, f)
            if random.random() > 0.6:
                ang = random.uniform(-10, 10)
                new_strokes = StrokeAugmenter.rotate(new_strokes, ang)
            if random.random() > 0.5:
                dx,dy = random.uniform(-15, 15), random.uniform(-15, 15)
                new_strokes = StrokeAugmenter.translate(new_strokes, dx, dy)
            if random.random() > 0.7:
                shx,shy = random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2)
                new_strokes = StrokeAugmenter.shear(new_strokes, shx, shy)
            if random.random() > 0.5:
                nl = random.uniform(0, 2)
                new_strokes = StrokeAugmenter.add_noise(new_strokes, nl)
            if random.random() > 0.7:
                jl = random.uniform(0, 1.5)
                new_strokes = StrokeAugmenter.jitter(new_strokes, jl)
            variants.append((new_strokes, label))
        return variants

def strokes_to_word_image(strokes, img_size=48):
    if not strokes:
        return None
    img = Image.new('L', (img_size, img_size), 255)
    draw = ImageDraw.Draw(img)
    all_pts = [pt for s in strokes for pt in s]
    if not all_pts:
        return transforms.ToTensor()(img)
    pts_arr = np.array(all_pts)
    min_x, min_y = pts_arr.min(axis=0)
    max_x, max_y = pts_arr.max(axis=0)
    pad = 0.1
    w, h = max_x - min_x, max_y - min_y
    if w == 0: w = 1
    if h == 0: h = 1
    min_x -= w * pad
    max_x += w * pad
    min_y -= h * pad
    max_y += h * pad
    w, h = max_x - min_x, max_y - min_y
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        pts = []
        for x, y in stroke:
            sx = int((x - min_x) / w * (img_size - 1))
            sy = int((y - min_y) / h * (img_size - 1))
            sx = max(0, min(img_size-1, sx))
            sy = max(0, min(img_size-1, sy))
            pts.append((sx, sy))
        for i in range(1, len(pts)):
            draw.line([pts[i-1], pts[i]], fill=0, width=2)
    img_tensor = transforms.ToTensor()(img)
    img_tensor = (img_tensor - 0.5) / 0.5
    return img_tensor

class WordCNN(nn.Module):
    def __init__(self, num_classes, img_size=48):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class TrainableWordRecognizer:
    def __init__(self):
        self.model = None
        self.label_to_idx = {}
        self.idx_to_label = {}
        self.trained = False
        self.load()
    def load(self):
        model_path = os.path.join('data', 'word_cnn.pth')
        label_path = os.path.join('data', 'word_labels.json')
        if os.path.exists(model_path) and os.path.exists(label_path):
            try:
                with open(label_path, 'r') as f:
                    self.label_to_idx = json.load(f)
                    self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
                self.model = WordCNN(len(self.label_to_idx)).to(device)
                self.model.load_state_dict(torch.load(model_path, map_location=device))
                self.model.eval()
                self.trained = True
                print(f"✅ Loaded word CNN: {len(self.label_to_idx)} classes")
            except Exception as e:
                print(f"Word CNN load error: {e}")
    def predict(self, strokes):
        if not self.trained:
            return "", 0.0
        img = strokes_to_word_image(strokes)
        if img is None:
            return "", 0.0
        img = img.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = self.model(img)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, 1)
            word = self.idx_to_label.get(idx.item(), "")
            return word, conf.item()
    def train(self, samples, epochs=15, batch_size=8, lr=0.001):
        if len(samples) < 3:
            return {"success": False, "message": "Need at least 3 word samples"}
        labels = sorted(set(s['text'].lower() for s in samples))
        self.label_to_idx = {l: i for i, l in enumerate(labels)}
        self.idx_to_label = {i: l for l, i in self.label_to_idx.items()}
        with open(os.path.join('data', 'word_labels.json'), 'w') as f:
            json.dump(self.label_to_idx, f, indent=2)
        class WordDataset(Dataset):
            def __init__(self, samples, label_map, augment=True):
                self.samples = samples
                self.label_map = label_map
                self.augment = augment
            def __len__(self): return len(self.samples)
            def __getitem__(self, idx):
                s = self.samples[idx]
                img = strokes_to_word_image(s['strokes'])
                if img is None:
                    img = torch.zeros(1,48,48)
                if self.augment:
                    if random.random()>0.5:
                        img = transforms.functional.rotate(img, random.uniform(-10,10))
                    if random.random()>0.5:
                        dx,dy = random.randint(-3,3), random.randint(-3,3)
                        img = transforms.functional.affine(img, angle=0, translate=(dx,dy), scale=1, shear=0)
                label = self.label_map[s['text'].lower()]
                return img, torch.tensor(label, dtype=torch.long)
        dataset = WordDataset(samples, self.label_to_idx, augment=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.model = WordCNN(len(labels)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        for epoch in range(epochs):
            self.model.train()
            total_loss, correct, total = 0,0,0
            for imgs, lbls in loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                optimizer.zero_grad()
                out = self.model(imgs)
                loss = criterion(out, lbls)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                _, pred = out.max(1)
                correct += pred.eq(lbls).sum().item()
                total += lbls.size(0)
            avg_loss = total_loss/len(loader)
            acc = 100*correct/total
            print(f"Word CNN Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {acc:.1f}%")
            scheduler.step(avg_loss)
        torch.save(self.model.state_dict(), os.path.join('data', 'word_cnn.pth'))
        self.trained = True
        self.model.eval()
        return {"success": True, "accuracy": f"{acc:.1f}%"}

def segment_strokes_into_words(strokes, gap_threshold=0.05):
    if not strokes:
        return []
    boxes = [(min(p[0] for p in s), max(p[0] for p in s)) for s in strokes]
    indexed = sorted(zip(strokes, boxes), key=lambda x: x[1][0])
    groups, cur, cur_max = [], [indexed[0][0]], indexed[0][1][1]
    for stroke, (min_x, max_x) in indexed[1:]:
        gap = min_x - cur_max
        if gap > gap_threshold:
            groups.append(cur)
            cur = [stroke]
            cur_max = max_x
        else:
            cur.append(stroke)
            cur_max = max(cur_max, max_x)
    if cur:
        groups.append(cur)
    return groups

class StrokeBasedRecognizer:
    def __init__(self):
        self.word_cnn = TrainableWordRecognizer()
    def recognize_sentence(self, strokes):
        groups = segment_strokes_into_words(strokes, gap_threshold=0.02)
        if not groups:
            return "", 0.0
        words, confs = [], []
        for group in groups:
            w, c = self.word_cnn.predict(group)
            if w:
                words.append(w)
                confs.append(c)
            else:
                words.append("?")
                confs.append(0.0)
        sentence = ' '.join(words)
        avg_conf = sum(confs)/len(confs) if confs else 0.0
        if avg_conf < 0.6 and EASYOCR_AVAILABLE:
            img = self._strokes_to_easyocr_image(strokes)
            if img is not None:
                try:
                    result = reader.readtext(img, detail=0, paragraph=True)
                    if result:
                        sentence = result[0].strip()
                        avg_conf = 0.7
                except:
                    pass
        return sentence, avg_conf
    def _strokes_to_easyocr_image(self, strokes, img_w=800, img_h=200):
        if not strokes: return None
        img = np.ones((img_h, img_w), dtype=np.uint8) * 255
        all_pts = [pt for s in strokes for pt in s]
        if not all_pts: return None
        pts_arr = np.array(all_pts)
        min_x, min_y = pts_arr.min(axis=0)
        max_x, max_y = pts_arr.max(axis=0)
        pad = 0.1
        w, h = max_x - min_x, max_y - min_y
        if w == 0: w = 1
        if h == 0: h = 1
        min_x -= w * pad
        max_x += w * pad
        min_y -= h * pad
        max_y += h * pad
        w, h = max_x - min_x, max_y - min_y
        for stroke in strokes:
            if len(stroke) < 2: continue
            pts = []
            for x, y in stroke:
                sx = int((x - min_x) / w * (img_w - 1))
                sy = int((y - min_y) / h * (img_h - 1))
                sx = max(0, min(img_w-1, sx))
                sy = max(0, min(img_h-1, sy))
                pts.append((sx, sy))
            for i in range(1, len(pts)):
                cv2.line(img, pts[i-1], pts[i], 0, 3)
        img = 255 - img
        return img

def add_word_sample(strokes, text, num_synthetic=4):
    path = os.path.join('data', 'training_data.json')
    data = []
    if os.path.exists(path):
        with open(path,'r') as f:
            data = json.load(f)
    original = {'label': text, 'strokes': strokes, 'timestamp': datetime.now().isoformat(), 'synthetic': False}
    data.append(original)
    augmenter = StrokeAugmenter()
    variants = augmenter.augment_sample(strokes, text, num_variants=num_synthetic)
    for synth_strokes, synth_label in variants:
        data.append({'label': synth_label, 'strokes': synth_strokes, 'timestamp': datetime.now().isoformat(), 'synthetic': True})
    with open(path,'w') as f:
        json.dump(data, f, indent=2)
    return True

def load_all_word_samples():
    path = os.path.join('data', 'training_data.json')
    if not os.path.exists(path): return []
    with open(path,'r') as f:
        data = json.load(f)
        samples = []
        for s in data:
            text = s.get('text') or s.get('label')
            strokes = s.get('strokes') or s.get('stokes')
            if text and strokes:
                samples.append({'text': text, 'strokes': strokes})
        return samples

stroke_recognizer = StrokeBasedRecognizer()
word_cnn_trainer = stroke_recognizer.word_cnn

if not word_cnn_trainer.trained:
    samples = load_all_word_samples()
    if len(samples) >= 3:
        print(f"\n🚀 Auto training Word CNN on {len(samples)} samples ...")
        result = word_cnn_trainer.train(samples, epochs=25)
        print(f"Training result: {result}")

# ---------------------------
# HTR API endpoints (unchanged)
# ---------------------------
@app.route('/predict', methods=['POST'])
def predict_strokes():
    data = request.json
    strokes = data.get('strokes', [])
    if not strokes:
        return jsonify({"text": "", "confidence": 0, "error": "No strokes"})
    raw_text, conf = stroke_recognizer.recognize_sentence(strokes)
    corrected_text, matched_entry = corrector.correct_sentence(raw_text)
    if matched_entry:
        structured = {
            "medicine": matched_entry["name"],
            "dosage": matched_entry["dosage"],
            "frequency": matched_entry["frequency"],
            "duration": "",
            "formatted": f"{matched_entry['name']} {matched_entry['dosage']} {matched_entry['frequency']}".strip()
        }
    else:
        words = corrected_text.split()
        medicine = words[0] if words else ""
        dosage_match = re.search(r'\d+(?:\.\d+)?\s*(mg|g|mcg|ml)', corrected_text, re.I)
        dosage = dosage_match.group(0) if dosage_match else ""
        freq_match = re.search(r'(\d+x?\s*daily|once\s*daily|twice\s*daily)', corrected_text, re.I)
        frequency = freq_match.group(0) if freq_match else ""
        structured = {"medicine": medicine, "dosage": dosage, "frequency": frequency, "duration": "", "formatted": corrected_text}
    return jsonify({"text": corrected_text, "confidence": conf, "structured": structured, "error": ""})

@app.route('/train', methods=['POST'])
def train_word():
    data = request.json
    strokes = data.get('strokes', [])
    text = data.get('label', '').strip()
    if not strokes or not text:
        return jsonify({"success": False, "error": "Missing strokes or label"})
    num_synthetic = data.get('num_synthetic', 4)
    add_word_sample(strokes, text, num_synthetic=num_synthetic)
    return jsonify({"success": True, "message": f"Word '{text}' saved. Run /train_model to retrain."})

@app.route('/train_model', methods=['POST'])
def train_model():
    epochs = request.json.get('epochs', 15)
    samples = load_all_word_samples()
    if len(samples) < 3:
        return jsonify({"success": False, "message": "Need at least 3 word samples"})
    result = word_cnn_trainer.train(samples, epochs=epochs)
    return jsonify(result)

@app.route('/training_stats', methods=['GET'])
def stats():
    samples = load_all_word_samples()
    unique = set(s['text'] for s in samples)
    path = os.path.join('data', 'training_data.json')
    real_count, synth_count = 0,0
    if os.path.exists(path):
        with open(path,'r') as f:
            data = json.load(f)
            for s in data:
                if s.get('synthetic', False): synth_count += 1
                else: real_count += 1
    return jsonify({"success": True, "stats": {
        "total_samples": len(samples), "real_samples": real_count, "synthetic_samples": synth_count,
        "unique_labels": len(unique), "model_trained": word_cnn_trainer.trained,
        "trocr_available": TROCR_AVAILABLE, "easyocr_available": EASYOCR_AVAILABLE,
        "medicine_db_size": len(MEDICINE_ENTRIES)
    }})

@app.route('/clear_training', methods=['POST'])
def clear():
    for f in ['training_data.json', 'word_cnn.pth', 'word_labels.json']:
        p = os.path.join('data', f)
        if os.path.exists(p): os.remove(p)
    word_cnn_trainer.trained = False
    return jsonify({"success": True, "message": "All training data cleared"})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "trocr_available": TROCR_AVAILABLE,
        "word_cnn_ready": word_cnn_trainer.trained,
        "easyocr_available": EASYOCR_AVAILABLE,
        "medicine_db_size": len(MEDICINE_ENTRIES)
    })

@app.route('/generate_prescription', methods=['POST'])
def generate_pdf():
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.colors import Color
        from io import BytesIO

        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4

        blue = Color(0.1, 0.45, 0.78)
        c.setFillColor(blue)
        c.rect(0, height - 150, width, 150, fill=1)
        c.setFillColor(Color(1, 1, 1))
        c.setFont("Helvetica-Bold", 28)
        c.drawCentredString(width / 2, height - 60, "GENERAL HOSPITAL")
        c.setFont("Helvetica", 14)
        c.drawCentredString(width / 2, height - 90, "Quality Healthcare")
        c.setFont("Helvetica-Bold", 20)
        c.drawCentredString(width / 2, height - 120, "MEDICAL PRESCRIPTION")

        date = request.json.get('date', datetime.now().strftime('%d-%b-%Y'))
        c.setFont("Helvetica", 12)
        c.drawString(width - 150, height - 40, f"Date: {date}")

        c.setStrokeColor(blue)
        c.line(50, height - 170, width - 50, height - 170)

        c.setFillColor(Color(0.2, 0.2, 0.2))
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, height - 200, "PATIENT INFORMATION")

        y = height - 230
        patient = request.json.get('patient', {})
        c.drawString(50, y, f"Name: {patient.get('name', 'Sarah Khan')}")
        c.drawString(width / 2, y, f"Age: {patient.get('age', '35')}")
        y -= 25
        c.drawString(50, y, f"Gender: {patient.get('gender', 'Female')}")
        c.drawString(width / 2, y, f"Doctor: {request.json.get('doctor', 'Dr. John')}")

        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y - 40, "PRESCRIBED MEDICINES")

        y -= 70
        c.setFillColor(Color(0.95, 0.95, 0.95))
        c.rect(50, y - 5, width - 100, 30, fill=1)
        c.setFillColor(Color(0.2, 0.2, 0.2))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(70, y + 10, "#")
        c.drawString(120, y + 10, "MEDICINE")
        c.drawString(280, y + 10, "DOSAGE")
        c.drawString(380, y + 10, "FREQUENCY")
        c.drawString(480, y + 10, "DURATION")

        y -= 40
        c.setFont("Helvetica", 11)
        medicines = request.json.get('medicines', [])
        for i, med in enumerate(medicines, 1):
            if y < 100:
                c.showPage()
                y = height - 100
            c.drawString(70, y, str(i))
            c.drawString(120, y, med.get('name', ''))
            c.drawString(280, y, med.get('dosage', ''))
            c.drawString(380, y, med.get('frequency', ''))
            c.drawString(480, y, med.get('duration', ''))
            y -= 25

        c.save()
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'prescription_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
        )
    except Exception as e:
        print(f"PDF generation error: {e}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'image' not in request.files:
        return jsonify({"text": "", "confidence": 0, "error": "No image"}), 400
    file = request.files['image']
    try:
        img = Image.open(file.stream).convert('RGB')
        if not TROCR_AVAILABLE:
            return jsonify({"text": "", "confidence": 0, "error": "TrOCR not available"})
        pixel_values = trocr_processor(images=img, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = trocr_model.generate(pixel_values, max_length=150)
            raw_text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        corrected_text, matched_entry = corrector.correct_sentence(raw_text)
        if matched_entry:
            structured = {
                "medicine": matched_entry["name"], "dosage": matched_entry["dosage"],
                "frequency": matched_entry["frequency"], "duration": "",
                "formatted": f"{matched_entry['name']} {matched_entry['dosage']} {matched_entry['frequency']}".strip()
            }
        else:
            words = corrected_text.split()
            medicine = words[0] if words else ""
            dosage_match = re.search(r'\d+(?:\.\d+)?\s*(mg|g|mcg|ml)', corrected_text, re.I)
            dosage = dosage_match.group(0) if dosage_match else ""
            freq_match = re.search(r'(\d+x?\s*daily|once\s*daily|twice\s*daily)', corrected_text, re.I)
            frequency = freq_match.group(0) if freq_match else ""
            structured = {"medicine": medicine, "dosage": dosage, "frequency": frequency, "duration": "", "formatted": corrected_text}
        return jsonify({"text": corrected_text, "confidence": 0.85, "structured": structured, "error": ""})
    except Exception as e:
        return jsonify({"text": "", "confidence": 0, "error": str(e)})

@app.route('/api/trained-labels', methods=['GET'])
@login_required
@role_required(['admin'])
def get_trained_labels():
    import json, os, re
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'training_data.json')
    if not os.path.exists(data_path):
        return jsonify({"medicines": [], "dosages": [], "frequencies": [], "units": [], "durations": []})

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    labels = []
    for item in data:
        label = item.get("label") or item.get("text") or item.get("word")
        if label:
            labels.append(label.strip())

    unique_labels = list(set(labels))
    categories = {"medicines": [], "dosages": [], "frequencies": [], "units": [], "durations": []}

    # Regex patterns for classification
    dosage_pattern = re.compile(r'^\d+(?:\.\d+)?\s*(mg|g|mcg|ml|iu)$', re.I)
    number_pattern = re.compile(r'^\d+(?:\.\d+)?$')
    frequency_pattern = re.compile(r'(\d+x|daily|once|twice|thrice|every|1\+|2\+|\d\s*[-+]?\s*\d)', re.I)
    unit_pattern = re.compile(r'^(tab|cap|syr|tablet|capsule|syrup|inj|injection)$', re.I)
    duration_pattern = re.compile(r'^\d+\s*(day|week|month|year)s?$', re.I)

    for lbl in unique_labels:
        lbl_lower = lbl.lower().strip()
        if dosage_pattern.match(lbl_lower) or number_pattern.match(lbl_lower):
            categories["dosages"].append(lbl)
        elif unit_pattern.match(lbl_lower):
            categories["units"].append(lbl)
        elif duration_pattern.match(lbl_lower):
            categories["durations"].append(lbl)
        elif frequency_pattern.search(lbl_lower):
            categories["frequencies"].append(lbl)
        else:
            categories["medicines"].append(lbl)

    # Remove duplicates and sort alphabetically
    for k in categories:
        categories[k] = sorted(list(set(categories[k])))

    return jsonify(categories)
# ---------------------------
# Serve frontend static files
# ---------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend')

@app.route('/')
def index():
    return send_file(os.path.join(FRONTEND_DIR, 'index.html'))

@app.route('/<path:path>')
def serve_frontend(path):
    file_path = os.path.join(FRONTEND_DIR, path)
    if os.path.exists(file_path) and not os.path.isdir(file_path):
        return send_file(file_path)
    return jsonify({"error": "Not found"}), 404

# ---------------------------
# Main
# ---------------------------
if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    try:
        patients_col.drop_index("patient_id_1")
        print("✅ Dropped obsolete 'patient_id_1' index from patients collection")
    except:
        pass

    print("="*70)
    print("🏥 Medical HTR Server with Patient & Visit Management")
    print("   - /api/login, /api/signup")
    print("   - Doctor: search patient by name/token, auto-fill age/gender")
    print("   - Pharmacist: search by token/name")
    print("   - Admin: statistics & user management")
    print("   - Patient token (6-digit) generated on registration")
    print("   - Smart frequency parsing (1+1+1 = 3x daily)")
    print("   - Dynamic alternative suggestions (name + dosage)")
    print("   - Duration field fully supported (days/weeks)")
    print("   - Medicine uniqueness enforced in application code (NAME + DOSAGE + UNIT)")
    print("="*70)
    app.run(host='0.0.0.0', port=5000, debug=True)