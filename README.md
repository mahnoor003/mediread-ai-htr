# MediRead AI – Intelligent Handwriting Recognition & Prescription Verification

**MediRead AI – Intelligent Handwriting Recognition & Prescription Verification**

## 1. Project Overview

MediRead AI is an intelligent healthcare application developed to recognize handwritten medical prescriptions in real time and convert them into structured digital records.

The system combines Artificial Intelligence, Computer Vision, Deep Learning, and Natural Language Processing (NLP) to assist doctors and pharmacists in reducing prescription misinterpretation and improving healthcare workflows.

Doctors can write medicine names using a digital writing interface, where handwriting strokes are captured and processed by an AI-based recognition model. The recognized information is organized into structured prescription fields, including medicine name, dosage, frequency, and duration.

The application provides dedicated dashboards for doctors, pharmacists, and administrators, supporting prescription creation, patient management, medicine inventory verification, and dispensing operations.

## 2. Abstract

MediRead AI is a real-time handwriting recognition and prescription management system designed to address medication-related errors caused by illegible handwritten prescriptions.

The system captures handwritten pen strokes through a digital writing interface and processes them using deep learning-based Handwritten Text Recognition (HTR) techniques. Its recognition pipeline uses CNN-based handwriting recognition to identify handwritten medicine names and supports structured prescription entry, including dosage, frequency, and duration.

The application provides dedicated dashboards for doctors, pharmacists, and administrators. Doctors can create digital prescriptions, while pharmacists can verify medicine availability against inventory, view prescription details, and manage dispensing operations. Administrators can manage users, patients, and system activities.

MediRead AI aims to improve prescription readability, streamline healthcare workflows, and contribute to safer medication management.

## 3. Problem Statement

Handwritten prescriptions remain common in many healthcare facilities. However, unclear handwriting, inconsistent medical terminology, and missing prescription details can create difficulties for pharmacists and increase the risk of medication errors.

Traditional OCR solutions generally focus on recognizing text from images and may struggle with cursive medical handwriting. They also lack integration with prescription management and pharmacy inventory workflows.

MediRead AI addresses these challenges by combining real-time handwriting capture, AI-based recognition, structured prescription management, and inventory verification in one integrated application.

## 4. Proposed Solution

MediRead AI provides an intelligent digital prescription workflow:

1. Doctors write medicine names using a digital writing canvas and stylus.
2. The system captures handwriting strokes in real time.
3. The AI recognition model processes handwriting and predicts the corresponding text.
4. Recognized medicine information is organized into structured prescription fields.
5. Doctors review and save the prescription.
6. A unique six-digit prescription token is generated.
7. Pharmacists retrieve prescriptions using the token or patient information.
8. Medicine availability is checked against pharmacy inventory.
9. Pharmacists can dispense available medicines and update inventory records.

The following screenshots showcase the MediRead AI application and its available interfaces.
<p align="center">
<img src="./WhatsApp%20Image%202026-04-20%20at%204.51.00%20PM.jpeg" width="48%" alt="MediRead AI project screenshot 1" /> &nbsp; <img src="./WhatsApp%20Image%202026-04-20%20at%204.53.33%20PM.jpeg" width="48%" alt="MediRead AI project screenshot 2" />
</p><p align="center">
<img src="./WhatsApp%20Image%202026-04-20%20at%205.00.28%20PM.jpeg" width="48%" alt="MediRead AI project screenshot 3" /> &nbsp; <img src="./WhatsApp%20Image%202026-05-02%20at%207.08.13%20PM.jpeg" width="48%" alt="MediRead AI project screenshot 4" />
</p><p align="center">
<img src="./WhatsApp%20Image%202026-05-02%20at%207.44.39%20PM.jpeg" width="48%" alt="MediRead AI project screenshot 5" /> &nbsp; <img src="./WhatsApp%20Image%202026-05-05%20at%204.17.45%20AM%20%281%29.jpeg" width="48%" alt="MediRead AI project screenshot 6" />
</p><p align="center">
<img src="./WhatsApp%20Image%202026-05-05%20at%204.17.45%20AM%20%282%29.jpeg" width="48%" alt="MediRead AI project screenshot 7" /> &nbsp; <img src="./WhatsApp%20Image%202026-05-05%20at%204.17.45%20AM.jpeg" width="48%" alt="MediRead AI project screenshot 8" />
</p><p align="center">
<img src="./WhatsApp%20Image%202026-05-05%20at%204.17.46%20AM.jpeg" width="48%" alt="MediRead AI project screenshot 9" /> &nbsp; <img src="./WhatsApp%20Image%202026-05-05%20at%204.17.47%20AM%20%281%29.jpeg" width="48%" alt="MediRead AI project screenshot 10" />
</p><p align="center">
<img src="./WhatsApp%20Image%202026-05-05%20at%204.17.57%20AM%20%282%29.jpeg" width="48%" alt="MediRead AI project screenshot 11" /> &nbsp; <img src="./WhatsApp%20Image%202026-05-05%20at%204.17.59%20AM%20%281%29.jpeg" width="48%" alt="MediRead AI project screenshot 12" />
</p>

## 5. Key Features

### 5.1 AI Handwriting Recognition

- Real-time handwriting input through a digital canvas.
- CNN-based handwritten word recognition.
- Recognition of medicine names and medical terminology.
- Training with collected and augmented handwriting samples.
- Manual correction of recognized text.

### 5.2 Doctor Dashboard

- Real-time prescription writing canvas.
- Undo, redo, and clear functionality.
- AI-generated handwriting recognition results.
- Structured medicine entry.
- Patient registration and search.
- Prescription history.
- Unique prescription token generation.
- PDF prescription generation.
- Handwriting sample collection and model training.

### 5.3 Pharmacist Dashboard

- Prescription search using six-digit tokens.
- Patient and prescription details.
- Medicine inventory management.
- Medicine availability verification.
- Alternative medicine suggestions based on available inventory.
- Dispensing management.
- Automatic inventory stock deduction.
- Low-stock identification.
- Dispensing history.

### 5.4 Admin Dashboard

- User management.
- Doctor and pharmacist account management.
- Patient registration.
- Prescription monitoring.
- System statistics and analytics.
- Trained medicine and terminology categories.

### 5.5 Prescription Management

- Structured digital prescriptions.
- Patient information management.
- Medicine name, unit, dosage, frequency, and duration.
- Prescription history.
- PDF export.
- Unique prescription identification tokens.

## 6. Dataset Collection and Data Processing

A significant part of MediRead AI involved collecting, preparing, processing, and organizing handwriting data for training and evaluating the recognition model.

### 6.1 Dataset Collection

- Collected handwritten prescription samples from multiple individuals.
- Prepared handwriting samples containing medicine names and relevant medical terminology.
- Used publicly available handwriting datasets, including IAM, for model development and experimentation.
- Organized collected samples with their corresponding text labels.
- Expanded the dataset to improve handwriting diversity and recognition performance.

### 6.2 Data Preprocessing

The collected handwriting data underwent preprocessing to make it suitable for model training.

The preprocessing workflow included:

- Organizing raw handwriting samples.
- Cleaning and filtering collected data.
- Associating handwriting samples with their correct text labels.
- Preparing handwriting representations for model input.
- Standardizing input data for consistent model processing.
- Preparing training and evaluation samples.

### 6.3 Data Augmentation

Data augmentation was used to increase the diversity of handwriting samples and improve model generalization.

The process included generating additional training variations from existing samples to expose the recognition model to different handwriting patterns.

### 6.4 Model Training and Evaluation

The prepared dataset was used for training and improving the handwriting recognition model.

The model development process involved:

- CNN-based handwriting recognition.
- Attention-based Handwritten Text Recognition experimentation.
- Comparison with existing OCR approaches.
- Model training using collected and augmented samples.
- Evaluation of recognition results.
- Continuous model improvement through additional training samples.

### 6.5 Dataset Availability

Due to the large size of the collected and processed dataset files, the complete datasets and certain training-related files could not be uploaded to GitHub.

GitHub repository size and file storage limitations made it impractical to include all the raw and processed data files.

However, the repository includes the available application source code, frontend implementation, sample images, and supporting project documentation.

The complete datasets are maintained separately and are not included in this repository.

## 7. System Architecture

MediRead AI follows a layered architecture consisting of four major layers.

### 7.1 Presentation Layer

- Doctor Dashboard
- Pharmacist Dashboard
- Admin Dashboard
- Public Landing Page

### 7.2 Application Layer

- Flask REST APIs
- Authentication and authorization
- Prescription management
- Inventory management
- Business logic

### 7.3 AI Processing Layer

- Handwriting preprocessing
- CNN-based recognition model
- Handwritten text prediction
- Recognition result processing

### 7.4 Data Layer

- MongoDB Atlas
- User records
- Patient records
- Prescription records
- Pharmacy inventory
- Training samples

## 8. System Workflow

```text
       Doctor Writes Prescription
                  |
                  v
        Real-Time Stroke Capture
                  |
                  v
        AI Handwriting Recognition
                  |
                  v
          Recognized Text
                  |
                  v
       Structured Prescription
                  |
                  v
         Save Prescription
                  |
                  v
       Generate Unique Token
                  |
                  v
        Pharmacist Dashboard
                  |
                  v
       Medicine Inventory Check
                  |
                  v
          Dispensing Process
                  |
                  v
        Update Inventory Records
```

## 9. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Backend | Flask, REST APIs |
| Frontend | HTML5, CSS3, JavaScript |
| AI / Machine Learning | PyTorch, CNN, HTR |
| OCR / Recognition | Computer Vision, TrOCR (experimental) |
| Database | MongoDB Atlas |
| Authentication | Session-based authentication, bcrypt |
| Image Processing | OpenCV, Pillow |
| Text Matching | RapidFuzz |
| PDF Generation | ReportLab |
| Development Tools | Visual Studio Code, Google Colab |
| Version Control | Git, GitHub |
| Hardware | XP-Pen Deco 640 / Digital Stylus |

## 10. Database Design

MediRead AI uses MongoDB Atlas for data storage.

Major collections include:

- **users:** User accounts, roles, and authentication information.
- **patients:** Patient details and unique patient tokens.
- **prescriptions:** Digital prescriptions, medicine details, and dispensing status.
- **inventorydb:** Medicine details, dosage, units, stock quantities, and alternatives.
- **visits:** Patient visit and prescription tracking information.

## 11. User Roles

| Role | Responsibilities |
|---|---|
| Doctor | Write prescriptions, recognize handwriting, manage patients, and generate prescriptions. |
| Pharmacist | Retrieve prescriptions, verify inventory, dispense medicines, and manage stock. |
| Administrator | Manage users, patients, prescriptions, and system statistics. |

## 12. Security and Privacy

- Role-based access control for doctors, pharmacists, and administrators.
- Password hashing.
- Session-based authentication.
- Environment variables for sensitive configuration.
- Restricted access to prescription and patient records.

**Disclaimer:** MediRead AI is an academic software project and is not a replacement for professional medical judgment. All recognized prescription information must be reviewed by authorized healthcare professionals.

## 13. Future Enhancements

- Improved recognition accuracy through larger and more diverse prescription datasets.
- Expanded medical terminology recognition.
- Advanced medicine autocomplete and predictive suggestions.
- Integration with verified drug interaction databases.
- Advanced dosage safety checks.
- Hospital EHR integration.
- Cloud deployment and production scalability.
- Enhanced real-time recognition performance.

**MediRead AI – Making Prescription Management Smarter with AI.**
