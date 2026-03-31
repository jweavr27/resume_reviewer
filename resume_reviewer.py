import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from anthropic import Anthropic
import PyPDF2
from docx import Document
import time
from dataclasses import dataclass, field
from typing import Optional

# ============================================
# CONFIGURATION - Customize these settings
# ============================================

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-api-key-here")

RESUME_FOLDER = "./resumes"
REFERENCE_FOLDER = "./reference_materials"
OUTPUT_FOLDER = "./output"

# ============================================
# DATA CLASSES FOR STRUCTURED CONFIGURATION
# ============================================

@dataclass
class EvaluationCriteria:
    """Structured evaluation criteria for resume review."""
    job_title: str = "Senior Software Engineer"
    required_skills: list = field(default_factory=lambda: ["Python", "SQL", "AWS"])
    preferred_skills: list = field(default_factory=lambda: ["Docker", "Kubernetes"])
    minimum_years_experience: int = 5
    required_education: str = "Bachelor's degree in Computer Science or related field"
    must_have_keywords: list = field(default_factory=lambda: ["leadership", "team"])
    nice_to_have: list = field(default_factory=lambda: ["certifications"])
    
    # Scoring weights (must sum to 100)
    weight_skills: int = 30
    weight_experience: int = 25
    weight_education: int = 15
    weight_keywords: int = 15
    weight_overall_fit: int = 15


@dataclass
class ReferenceMaterials:
    """Container for all reference materials."""
    job_description: str = ""
    company_info: str = ""
    team_info: str = ""
    culture_values: str = ""
    additional_context: str = ""
    
    def has_content(self) -> bool:
        """Check if any reference materials are loaded."""
        return any([
            self.job_description,
            self.company_info,
            self.team_info,
            self.culture_values,
            self.additional_context
        ])
    
    def to_prompt_section(self) -> str:
        """Convert reference materials to a formatted prompt section."""
        sections = []
        
        if self.job_description:
            sections.append(f"""### JOB DESCRIPTION:
{self.job_description}""")
        
        if self.company_info:
            sections.append(f"""### COMPANY INFORMATION:
{self.company_info}""")
        
        if self.team_info:
            sections.append(f"""### TEAM INFORMATION:
{self.team_info}""")
        
        if self.culture_values:
            sections.append(f"""### COMPANY CULTURE & VALUES:
{self.culture_values}""")
        
        if self.additional_context:
            sections.append(f"""### ADDITIONAL CONTEXT:
{self.additional_context}""")
        
        return "\n\n".join(sections)


# ============================================
# FILE PARSING FUNCTIONS
# ============================================

def extract_text_from_pdf(file_path: str) -> str:
    """Extract text content from a PDF file."""
    text = ""
    try:
        with open(file_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
    return text


def extract_text_from_docx(file_path: str) -> str:
    """Extract text content from a DOCX file."""
    text = ""
    try:
        doc = Document(file_path)
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
                text += "\n"
    except Exception as e:
        print(f"Error reading DOCX {file_path}: {e}")
    return text


def extract_text_from_txt(file_path: str) -> str:
    """Extract text content from a TXT file."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()
    except UnicodeDecodeError:
        try:
            with open(file_path, "r", encoding="latin-1") as file:
                return file.read()
        except Exception as e:
            print(f"Error reading TXT {file_path}: {e}")
            return ""
    except Exception as e:
        print(f"Error reading TXT {file_path}: {e}")
        return ""


def load_document(file_path: str) -> str:
    """Load and extract text from any supported document."""
    file_path = Path(file_path)
    
    if not file_path.exists():
        return ""
    
    extension = file_path.suffix.lower()
    
    if extension == ".pdf":
        return extract_text_from_pdf(str(file_path))
    elif extension == ".docx":
        return extract_text_from_docx(str(file_path))
    elif extension in [".txt", ".md"]:
        return extract_text_from_txt(str(file_path))
    else:
        print(f"Unsupported file format: {extension}")
        return ""


# ============================================
# REFERENCE MATERIALS LOADER
# ============================================

class ReferenceMaterialsLoader:
    """Load and manage reference materials from files."""
    
    # Default filename mappings
    FILE_MAPPINGS = {
        "job_description": [
            "job_description.txt",
            "job_description.pdf",
            "job_description.docx",
            "jd.txt",
            "jd.pdf",
            "position.txt"
        ],
        "company_info": [
            "company_info.txt",
            "company.txt",
            "about_company.txt",
            "company_info.pdf"
        ],
        "team_info": [
            "team_info.txt",
            "team.txt",
            "department.txt",
            "team_info.pdf"
        ],
        "culture_values": [
            "culture.txt",
            "values.txt",
            "company_values.txt",
            "culture_values.txt"
        ],
        "additional_context": [
            "additional.txt",
            "context.txt",
            "notes.txt",
            "requirements.txt"
        ]
    }
    
    def __init__(self, reference_folder: str):
        self.reference_folder = Path(reference_folder)
    
    def find_file(self, possible_names: list) -> Optional[Path]:
        """Find the first matching file from a list of possible names."""
        for name in possible_names:
            file_path = self.reference_folder / name
            if file_path.exists():
                return file_path
        return None
    
    def load_all(self) -> ReferenceMaterials:
        """Load all reference materials from the folder."""
        materials = ReferenceMaterials()
        
        if not self.reference_folder.exists():
            print(f"Reference folder not found: {self.reference_folder}")
            return materials
        
        # Load each type of reference material
        for field_name, possible_files in self.FILE_MAPPINGS.items():
            file_path = self.find_file(possible_files)
            if file_path:
                content = load_document(str(file_path))
                setattr(materials, field_name, content)
                print(f"  ✓ Loaded {field_name} from {file_path.name}")
        
        # Also load any additional files not in the mappings
        self._load_additional_files(materials)
        
        return materials
    
    def _load_additional_files(self, materials: ReferenceMaterials):
        """Load any additional reference files not covered by mappings."""
        known_files = set()
        for files in self.FILE_MAPPINGS.values():
            known_files.update(files)
        
        additional_content = []
        for file_path in self.reference_folder.iterdir():
            if file_path.is_file() and file_path.name not in known_files:
                if file_path.suffix.lower() in ['.txt', '.pdf', '.docx', '.md']:
                    content = load_document(str(file_path))
                    if content:
                        additional_content.append(f"--- {file_path.name} ---\n{content}")
                        print(f"  ✓ Loaded additional file: {file_path.name}")
        
        if additional_content:
            existing = materials.additional_context
            new_content = "\n\n".join(additional_content)
            materials.additional_context = f"{existing}\n\n{new_content}".strip()
    
    def load_from_file(self, file_path: str, material_type: str) -> str:
        """Load a specific reference material from a file path."""
        return load_document(file_path)


# ============================================
# CLAUDE AI AGENT
# ============================================

class ResumeReviewAgent:
    """Agent that uses Claude to review resumes against criteria."""
    
    def __init__(self, api_key: str, reference_materials: ReferenceMaterials = None):
        self.client = Anthropic(api_key=api_key)
        self.model = "claude-sonnet-4-20250514"
        self.reference_materials = reference_materials or ReferenceMaterials()
    
    def create_review_prompt(
        self,
        resume_text: str,
        criteria: EvaluationCriteria
    ) -> str:
        """Create a structured prompt for resume review."""
        
        # Build reference materials section
        reference_section = ""
        if self.reference_materials.has_content():
            reference_section = f"""
## REFERENCE MATERIALS:

{self.reference_materials.to_prompt_section()}

---
"""
        
        return f"""You are an expert HR recruiter and resume reviewer. Your task is to thoroughly analyze the provided resume against the job requirements and evaluation criteria.

{reference_section}
## EVALUATION CRITERIA:

**Target Position:** {criteria.job_title}

**Required Skills:** {', '.join(criteria.required_skills)}

**Preferred Skills:** {', '.join(criteria.preferred_skills)}

**Minimum Years of Experience:** {criteria.minimum_years_experience}

**Required Education:** {criteria.required_education}

**Must-Have Keywords/Competencies:** {', '.join(criteria.must_have_keywords)}

**Nice-to-Have:** {', '.join(criteria.nice_to_have)}

**Scoring Weights:**
- Skills Match: {criteria.weight_skills}%
- Experience: {criteria.weight_experience}%
- Education: {criteria.weight_education}%
- Keywords/Competencies: {criteria.weight_keywords}%
- Overall Fit: {criteria.weight_overall_fit}%

## RESUME CONTENT:

{resume_text}

## YOUR TASK:

Carefully analyze this resume considering:
1. How well the candidate matches the job description (if provided)
2. Technical skills alignment with requirements
3. Experience level and relevance
4. Education and certifications
5. Cultural fit indicators (if company values are provided)
6. Any red flags or concerns

Provide your evaluation in the following JSON format ONLY (no other text):

{{
    "candidate_name": "Name if found, otherwise 'Unknown'",
    "email": "Email if found, otherwise 'Not provided'",
    "phone": "Phone if found, otherwise 'Not provided'",
    "current_title": "Current or most recent job title",
    "current_company": "Current or most recent company",
    
    "scores": {{
        "skills_score": <0-100>,
        "experience_score": <0-100>,
        "education_score": <0-100>,
        "keywords_score": <0-100>,
        "overall_fit_score": <0-100>
    }},
    
    "overall_score": <weighted average 0-100>,
    "recommendation": "STRONG YES | YES | MAYBE | NO | STRONG NO",
    
    "years_experience_detected": <number or null>,
    "education_match": true/false,
    "education_details": "Degree and institution if found",
    
    "required_skills_found": ["list"],
    "required_skills_missing": ["list"],
    "preferred_skills_found": ["list"],
    "keywords_found": ["list"],
    
    "job_description_alignment": {{
        "alignment_score": <0-100>,
        "matching_responsibilities": ["list of matching job responsibilities"],
        "gaps": ["list of gaps between JD and resume"]
    }},
    
    "strengths": ["list of 3-5 key strengths"],
    "concerns": ["list of any concerns or red flags"],
    "culture_fit_notes": "Notes on potential culture fit if company values were provided",
    
    "interview_questions": ["3 suggested interview questions based on resume review"],
    
    "summary": "3-4 sentence summary of the candidate's fit for the role"
}}

Be thorough, fair, and objective in your assessment. Base your evaluation on evidence from the resume and alignment with the provided materials."""

    def review_resume(
        self,
        resume_text: str,
        criteria: EvaluationCriteria
    ) -> dict:
        """Send resume to Claude for review and parse response."""
        
        if not resume_text.strip():
            return {
                "error": "Empty resume content",
                "overall_score": 0,
                "recommendation": "NO"
            }
        
        prompt = self.create_review_prompt(resume_text, criteria)
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=3000,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            response_text = response.content[0].text
            
            # Clean response if needed (remove markdown code blocks)
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
            
            result = json.loads(response_text)
            return result
            
        except json.JSONDecodeError as e:
            print(f"  ⚠ Error parsing JSON response: {e}")
            return {
                "error": f"JSON parsing error: {e}",
                "raw_response": response_text if 'response_text' in locals() else None,
                "overall_score": 0,
                "recommendation": "REVIEW MANUALLY"
            }
        except Exception as e:
            print(f"  ⚠ API error: {e}")
            return {
                "error": str(e),
                "overall_score": 0,
                "recommendation": "REVIEW MANUALLY"
            }


# ============================================
# BATCH PROCESSING
# ============================================

def get_resume_files(folder_path: str) -> list:
    """Get all resume files from the specified folder."""
    folder = Path(folder_path)
    supported_extensions = ['.pdf', '.docx', '.txt']
    
    files = []
    for ext in supported_extensions:
        files.extend(folder.glob(f"*{ext}"))
        files.extend(folder.glob(f"*{ext.upper()}"))
    
    return sorted(files)


def process_all_resumes(
    resume_folder: str,
    output_folder: str,
    criteria: EvaluationCriteria,
    reference_materials: ReferenceMaterials,
    api_key: str,
    delay_between_calls: float = 1.0
) -> pd.DataFrame:
    """Process all resumes in a folder and save results."""
    
    # Initialize agent with reference materials
    agent = ResumeReviewAgent(api_key, reference_materials)
    
    # Get all resume files
    resume_files = get_resume_files(resume_folder)
    total_files = len(resume_files)
    
    print(f"\n{'='*60}")
    print("RESUME REVIEW AGENT - PROCESSING")
    print(f"{'='*60}")
    print(f"Found {total_files} resumes to process")
    print(f"Target position: {criteria.job_title}")
    print(f"Reference materials loaded: {reference_materials.has_content()}")
    print(f"{'='*60}\n")
    
    results = []
    
    for index, file_path in enumerate(resume_files, 1):
        print(f"[{index}/{total_files}] Processing: {file_path.name}")
        
        # Extract text from resume
        resume_text = load_document(str(file_path))
        
        if not resume_text.strip():
            print(f"  ⚠ Warning: Could not extract text")
            results.append({
                "file_name": file_path.name,
                "error": "Could not extract text",
                "overall_score": 0,
                "recommendation": "REVIEW MANUALLY"
            })
            continue
        
        # Review with Claude
        review = agent.review_resume(resume_text, criteria)
        review["file_name"] = file_path.name
        
        # Display quick summary
        score = review.get("overall_score", "N/A")
        recommendation = review.get("recommendation", "N/A")
        name = review.get("candidate_name", "Unknown")
        print(f"  ✓ {name} | Score: {score} | Rec: {recommendation}")
        
        results.append(review)
        
        # Rate limiting
        if index < total_files:
            time.sleep(delay_between_calls)
    
    # Create DataFrame and save results
    df = save_results(results, output_folder, criteria)
    
    return df


def save_results(
    results: list,
    output_folder: str,
    criteria: EvaluationCriteria
) -> pd.DataFrame:
    """Save results to multiple formats."""
    
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Flatten nested dictionaries for Excel
    flat_results = []
    for r in results:
        flat = {
            "file_name": r.get("file_name"),
            "candidate_name": r.get("candidate_name"),
            "email": r.get("email"),
            "phone": r.get("phone"),
            "current_title": r.get("current_title"),
            "current_company": r.get("current_company"),
            "overall_score": r.get("overall_score"),
            "recommendation": r.get("recommendation"),
            "years_experience": r.get("years_experience_detected"),
            "education_match": r.get("education_match"),
            "education_details": r.get("education_details"),
            "required_skills_found": ", ".join(r.get("required_skills_found", [])),
            "required_skills_missing": ", ".join(r.get("required_skills_missing", [])),
            "preferred_skills_found": ", ".join(r.get("preferred_skills_found", [])),
            "strengths": " | ".join(r.get("strengths", [])),
            "concerns": " | ".join(r.get("concerns", [])),
            "summary": r.get("summary"),
            "interview_questions": " | ".join(r.get("interview_questions", [])),
            "error": r.get("error")
        }
        
        # Add individual scores if available
        scores = r.get("scores", {})
        flat["skills_score"] = scores.get("skills_score")
        flat["experience_score"] = scores.get("experience_score")
        flat["education_score"] = scores.get("education_score")
        flat["keywords_score"] = scores.get("keywords_score")
        flat["overall_fit_score"] = scores.get("overall_fit_score")
        
        # Add JD alignment if available
        jd_alignment = r.get("job_description_alignment", {})
        flat["jd_alignment_score"] = jd_alignment.get("alignment_score")
        flat["jd_gaps"] = " | ".join(jd_alignment.get("gaps", []))
        
        flat_results.append(flat)
    
    df = pd.DataFrame(flat_results)
    
    # Sort by overall score descending
    if "overall_score" in df.columns:
        df = df.sort_values("overall_score", ascending=False)
    
    # Save to Excel with formatting
    excel_path = Path(output_folder) / f"resume_review_results_{timestamp}.xlsx"
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Main results sheet
        df.to_excel(writer, sheet_name='All Results', index=False)
        
        # Top candidates sheet
        if "overall_score" in df.columns:
            top_candidates = df[df["recommendation"].isin(["STRONG YES", "YES"])].head(20)
            top_candidates.to_excel(writer, sheet_name='Top Candidates', index=False)
        
        # Summary statistics sheet
        summary_data = {
            "Metric": [
                "Total Resumes",
                "Average Score",
                "Strong Yes Count",
                "Yes Count",
                "Maybe Count",
                "No Count",
                "Strong No Count",
                "Review Manually Count"
            ],
            "Value": [
                len(df),
                df["overall_score"].mean() if "overall_score" in df.columns else "N/A",
                len(df[df["recommendation"] == "STRONG YES"]) if "recommendation" in df.columns else 0,
                len(df[df["recommendation"] == "YES"]) if "recommendation" in df.columns else 0,
                len(df[df["recommendation"] == "MAYBE"]) if "recommendation" in df.columns else 0,
                len(df[df["recommendation"] == "NO"]) if "recommendation" in df.columns else 0,
                len(df[df["recommendation"] == "STRONG NO"]) if "recommendation" in df.columns else 0,
                len(df[df["recommendation"] == "REVIEW MANUALLY"]) if "recommendation" in df.columns else 0
            ]
        }
        pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
    
    print(f"\n✓ Excel saved: {excel_path}")
    
    # Save full JSON
    json_path = Path(output_folder) / f"resume_review_detailed_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"✓ Detailed JSON saved: {json_path}")
    
    # Print summary
    print_summary(df)
    
    return df


def print_summary(df: pd.DataFrame):
    """Print a summary of the review results."""
    print(f"\n{'='*60}")
    print("REVIEW SUMMARY")
    print(f"{'='*60}")
    
    print(f"\nTotal resumes reviewed: {len(df)}")
    
    if "overall_score" in df.columns:
        valid_scores = df["overall_score"].dropna()
        if len(valid_scores) > 0:
            print(f"Average score: {valid_scores.mean():.1f}")
            print(f"Highest score: {valid_scores.max()}")
            print(f"Lowest score: {valid_scores.min()}")
    
    if "recommendation" in df.columns:
        print("\nRecommendation breakdown:")
        for rec, count in df["recommendation"].value_counts().items():
            print(f"  {rec}: {count}")
    
    if "overall_score" in df.columns and len(df) > 0:
        print("\n🏆 Top 5 Candidates:")
        top_5 = df.nlargest(5, "overall_score")[
            ["file_name", "candidate_name", "overall_score", "recommendation"]
        ]
        print(top_5.to_string(index=False))
    
    print(f"\n{'='*60}")


# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main entry point for the resume reviewer."""
    
    # Verify API key
    if ANTHROPIC_API_KEY == "your-api-key-here":
        print("ERROR: Please set your ANTHROPIC_API_KEY")
        print("You can set it as an environment variable:")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        exit(1)
    
    # Create folders if needed
    Path(RESUME_FOLDER).mkdir(parents=True, exist_ok=True)
    Path(REFERENCE_FOLDER).mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
    
    # Load reference materials
    print("\n📚 Loading reference materials...")
    loader = ReferenceMaterialsLoader(REFERENCE_FOLDER)
    reference_materials = loader.load_all()
    
    if not reference_materials.has_content():
        print("  ℹ No reference materials found. Using criteria only.")
        print(f"  Add files to {REFERENCE_FOLDER}/ to include job description, etc.")
    
    # Define evaluation criteria
    criteria = EvaluationCriteria(
        job_title="Senior Software Engineer",
        required_skills=["Python", "SQL", "AWS", "REST APIs"],
        preferred_skills=["Docker", "Kubernetes", "Machine Learning", "TypeScript"],
        minimum_years_experience=5,
        required_education="Bachelor's degree in Computer Science or related field",
        must_have_keywords=["leadership", "team collaboration", "agile", "problem-solving"],
        nice_to_have=["open source", "public speaking", "mentoring", "certifications"],
        weight_skills=30,
        weight_experience=25,
        weight_education=15,
        weight_keywords=15,
        weight_overall_fit=15
    )
    
    # Check for resumes
    resume_files = get_resume_files(RESUME_FOLDER)
    if not resume_files:
        print(f"\n❌ No resumes found in {RESUME_FOLDER}/")
        print("Please add PDF, DOCX, or TXT resume files.")
        exit(1)
    
    # Process all resumes
    results_df = process_all_resumes(
        resume_folder=RESUME_FOLDER,
        output_folder=OUTPUT_FOLDER,
        criteria=criteria,
        reference_materials=reference_materials,
        api_key=ANTHROPIC_API_KEY,
        delay_between_calls=1.0
    )
    
    print("\n✅ Done! Check the output folder for results.")


if __name__ == "__main__":
    main()
