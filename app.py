import streamlit as st
import pandas as pd
from pydantic import BaseModel, Field
from typing import List, Optional
from google import genai
from google.genai import types
from PIL import Image
import io

# --- 1. Define Schemas for Different Document Types ---

# Schema A: Medical Prescriptions / Records
class Medication(BaseModel):
    drug_name: str = Field(description="Name of the medicine or drug.")
    dosage: str = Field(description="Dosage instruction (e.g., 500mg, 1 tablet).")
    frequency: str = Field(description="How often to take it (e.g., Twice a day, Once before food).")
    duration: Optional[str] = Field(None, description="Duration of the course (e.g., 5 days, 1 month).")

class MedicalDocumentSchema(BaseModel):
    patient_name: Optional[str] = Field(None, description="Name of the patient if visible.")
    doctor_or_hospital: Optional[str] = Field(None, description="Name of the doctor, clinic, or hospital.")
    visit_date: Optional[str] = Field(None, description="Date of the document or prescription.")
    diagnoses_or_symptoms: List[str] = Field(description="List of symptoms, conditions, or diagnoses mentioned.")
    prescribed_medications: List[Medication] = Field(default=[], description="List of all medications prescribed.")

# Schema B: Old Records / Legal / Heritage Documents
class HistoricRecordSchema(BaseModel):
    document_title_type: str = Field(description="Type of document (e.g., Property Deed, Birth Certificate, Agreement, Letter).")
    primary_parties_involved: List[str] = Field(description="Names of main people, buyers, sellers, or organizations mentioned.")
    estimated_date: Optional[str] = Field(None, description="Any dates mentioned in the text (Year/Month/Day).")
    key_locations: List[str] = Field(description="Geographic places, cities, or property boundaries mentioned.")
    summary_of_content: str = Field(description="A brief, clear summary of what this document states or records.")


# --- 2. AI Processing Function ---
def process_document_image(image_bytes: bytes, doc_type: str, api_key: str):
    try:
        client = genai.Client(api_key=api_key)
        
        # Determine schema and system instructions based on user selection
        if doc_type == "Medical Document / Prescription":
            target_schema = MedicalDocumentSchema
            prompt_instruction = "Extract patient details, clinical findings, and explicit medication schedules."
        else:
            target_schema = HistoricRecordSchema
            prompt_instruction = "Extract key historical entities, names, locations, dates, and summarize the intent of this record."

        # Pass the raw image directly into Gemini (Multimodal capability)
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg",
        )

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                image_part,
                f"Analyze this scanned document image. {prompt_instruction} Return the data strictly mapped to the requested structural schema."
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=target_schema,
                temperature=0.1
            ),
        )
        return target_schema.model_validate_json(response.text)
    except Exception as e:
        st.error(f"Error processing document: {e}")
        return None

# --- 3. Streamlit Interface ---
st.set_page_config(page_title="DocuParse AI", page_icon="📄", layout="wide")

st.title("📄 DocuParse AI: Intelligent Document Ingestion Engine")
st.write("Convert scanned medical prescriptions, hand-written notes, and old records into clean, digital structured formats instantly.")

# Sidebar Configuration
st.sidebar.header("Settings")
api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")
st.sidebar.markdown("[Get API Key](https://aistudio.google.com/)")

doc_type = st.sidebar.selectbox(
    "Select Document Domain",
    ["Medical Document / Prescription", "Old Historical/Legal Record"]
)

# File Uploader
uploaded_file = st.file_uploader("Upload Scanned Document Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image bytes
    img_bytes = uploaded_file.read()
    
    # UI Layout Split
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📷 Uploaded Scan View")
        image = Image.open(io.BytesIO(img_bytes))
        st.image(image, caption="Uploaded Document", use_container_width=True)
        
        process_btn = st.button("Extract Data & Digitize", type="primary")

    with col2:
        st.subheader("⚡ Structured Digital Records")
        
        if process_btn:
            if not api_key:
                st.warning("Please configure your Gemini API Key in the sidebar.")
            else:
                with st.spinner("AI Vision is analyzing handwriting, context, and structural layout..."):
                    result = process_document_image(img_bytes, doc_type, api_key)
                    
                    if result:
                        st.success("Extraction Complete!")
                        
                        # Dynamically display the results based on the schema returned
                        if doc_type == "Medical Document / Prescription":
                            st.write(f"**Patient Name:** {result.patient_name or 'Not Found'}")
                            st.write(f"**Hospital/Doctor:** {result.doctor_or_hospital or 'Not Found'}")
                            st.write(f"**Date:** {result.visit_date or 'Not Found'}")
                            st.write(f"**Symptoms/Diagnosis:** {', '.join(result.diagnoses_or_symptoms)}")
                            
                            st.markdown("### 💊 Parsed Medication Schedule")
                            if result.prescribed_medications:
                                med_dicts = [med.model_dump() for med in result.prescribed_medications]
                                st.dataframe(pd.DataFrame(med_dicts), use_container_width=True)
                            else:
                                st.info("No medications extracted.")
                                
                        else:  # Historical Records
                            st.write(f"**Document Classification:** {result.document_title_type}")
                            st.write(f"**Detected Date:** {result.estimated_date or 'Not Found'}")
                            st.write(f"**Parties Involved:** {', '.join(result.primary_parties_involved)}")
                            st.write(f"**Locations Referenced:** {', '.join(result.key_locations)}")
                            st.info(f"**AI Content Summary:** {result.summary_of_content}")