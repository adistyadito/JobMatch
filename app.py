from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename
import os
import tempfile
import os
from dotenv import load_dotenv
import shutil
import json
from sentence_transformers import SentenceTransformer, util
import csv
import ast
from collections import defaultdict
import google.generativeai as genai
from neo4j import GraphDatabase
import pandas as pd
from pyvis.network import Network


# Inisialisasi aplikasi Flask
app = Flask(__name__)
load_dotenv()  # Memuat variabel lingkungan dari file .env jika ada
# Penting: SECRET_KEY untuk session management. Ganti dengan string acak yang kuat!
# Contoh: secrets.token_hex(24)
app.secret_key = os.getenv('FLASK_SECRET_KEY')


# Konfigurasi folder untuk menyimpan file yang diunggah
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Batasan ukuran file (opsional, contoh: 5 MB sesuai permintaan HTML)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024 

# Set ekstensi file yang diizinkan untuk diunggah (misal: PDF, DOCX)
ALLOWED_EXTENSIONS = {'pdf', 'doc', 'docx'}

# --- Neo4j Functions ---
NEO4J_URI = os.getenv('NEO4J_URI')
NEO4J_USER = os.getenv('NEO4J_USER')
NEO4J_PASS = os.getenv('NEO4J_PASS')

# --- Load model semantic MiniLM ---
# Model ini akan dimuat sekali saat aplikasi dimulai
model = None
try:
    model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
    print("INFO: SentenceTransformer model loaded successfully.")
except Exception as e:
    print(f"ERROR: Gagal memuat model SentenceTransformer: {e}. Pastikan Anda memiliki koneksi internet atau model sudah diunduh.")

# --- Load job data from CSV ---
def load_job_data(job_csv_path):
    job_data = {}
    if os.path.exists(job_csv_path):
        try:
            with open(job_csv_path, mode="r", encoding="utf-8") as file:
                reader = csv.DictReader(file, delimiter=";")
                for row in reader:
                    position = row.get("position_title")
                    required_skills_str = row.get("required_skills", "[]")
                    try:
                        # ast.literal_eval lebih aman daripada eval()
                        skills = ast.literal_eval(required_skills_str)
                        if isinstance(skills, list):
                            skills = [s.strip().lower() for s in skills if s and s.strip()]
                        else:
                            skills = [] # Jika bukan list, jadikan kosong
                    except (ValueError, SyntaxError):
                        skills = [] # Handle error jika string tidak valid untuk eval
                    if position:
                        job_data[position] = {"required_skills": skills}
            print(f"INFO: {len(job_data)} job entries loaded from {job_csv_path}")
        except Exception as e:
            print(f"ERROR: Gagal memuat data pekerjaan dari CSV '{job_csv_path}': {e}")
    else:
        print(f"ERROR: File job requirement tidak ditemukan di: {job_csv_path}")
    return job_data

job_csv_path = os.path.join(os.path.dirname(__file__), "jobRequirement.csv")
job_data = load_job_data(job_csv_path)

# Fungsi untuk memeriksa apakah ekstensi file diizinkan
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Extract text from PDF/DOCX ---
def extract_text(file_path):
    import pdfplumber
    from docx import Document
    ext = os.path.splitext(file_path)[-1].lower()
    text = ""
    try:
        if ext == ".pdf":
            with pdfplumber.open(file_path) as pdf:
                # Menggabungkan semua teks dari halaman yang tidak kosong
                text = "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
        elif ext == ".docx":
            doc = Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
        else:
            print(f"WARNING: Format file tidak didukung: {ext}. Hanya PDF dan DOCX yang didukung.")
            return ""
        return text if text else ""
    except Exception as e:
        print(f"ERROR: Gagal mengekstrak teks dari file {os.path.basename(file_path)}: {e}")
        return ""

# --- Gemini API Key (replace with your key or use env var) ---
API_KEY = os.getenv('GOOGLE_API_KEY')
if API_KEY == 'YOUR_GEMINI_API_KEY':
    st.warning("GOOGLE_API_KEY environment variable not set. Please set it for Gemini extraction.")
else:
    genai.configure(api_key=API_KEY)

# --- Gemini NER extraction ---
def extract_ner_from_cv(text, prompt_template):
    if not text or len(text.strip()) < 50:
        return {"error": "Teks CV terlalu pendek atau tidak valid untuk diproses."}
    if "{text}" not in prompt_template:
        print("WARNING: Prompt template tidak mengandung placeholder '{text}'. Teks CV tidak akan disertakan!")
    final_prompt = prompt_template.format(text=text)
    try:
        model_gemini = genai.GenerativeModel("gemini-1.5-flash-latest")
        response = model_gemini.generate_content(final_prompt)
        response_text = response.text.strip()
        
        # Logika untuk mencari blok JSON
        json_block = None
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            if json_end != -1:
                json_block = response_text[json_start:json_end].strip()
        
        # Fallback jika tidak ada "```json" tapi ada "```"
        if json_block is None and "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            if json_end != -1:
                json_block = response_text[json_start:json_end].strip()
        
        # Jika tidak ada blok kode sama sekali, anggap seluruh response adalah JSON
        if json_block is None:
            json_block = response_text
        
        # Perbaikan syntax JSON kustom dari prompt
        json_block = json_block.replace('kurwal(', '{').replace(')', '}')
        
        return json.loads(json_block)
    except json.JSONDecodeError as e:
        print(f"ERROR: Struktur JSON dari model tidak valid: {e}\nRaw Response: {response_text}")
        return {"error": f"Struktur JSON dari model tidak valid: {e}", "raw_response": response_text}
    except Exception as e:
        print(f"ERROR: Terjadi kesalahan API Gemini: {e}\nRaw Response: {response.text if 'response' in locals() else 'No response object'}")
        return {"error": f"Terjadi kesalahan API Gemini: {e}", "raw_response": response.text if 'response' in locals() else "Tidak ada objek respons"}

prompt_file_path = os.path.join(os.path.dirname(__file__), "prompt.txt")
try:
    with open(prompt_file_path, 'r', encoding='utf-8') as f:
        cv_extraction_prompt = f.read().strip()
    print("INFO: Gemini prompt loaded from file.")
except FileNotFoundError:
    print(f"ERROR: File prompt.txt tidak ditemukan di: {prompt_file_path}")
    cv_extraction_prompt = None  # Beri nilai None jika file tidak ditemukan

# --- Semantic similarity ---
def calculate_semantic_similarity(skill_list1, skill_list2):
    if not skill_list1 or not skill_list2 or model is None:
        print("WARNING: Skill list kosong atau model tidak termuat. Mengembalikan skor 0.0.")
        return 0.0
    text1 = ', '.join(skill_list1)
    text2 = ', '.join(skill_list2)
    try:
        emb1 = model.encode(text1, convert_to_tensor=True)
        emb2 = model.encode(text2, convert_to_tensor=True)
        score = util.pytorch_cos_sim(emb1, emb2).item()
        return score
    except Exception as e:
        print(f"WARNING: Gagal menghitung similaritas semantik: {e}. Mengembalikan skor 0.0.")
        return 0.0



def get_neo4j_driver(uri, username, password):
    try:
        driver = GraphDatabase.driver(uri, auth=(username, password))
        driver.verify_connectivity() # Tes koneksi
        return driver
    except Exception as e:
        print(f"ERROR: Gagal terhubung ke Neo4j di {uri}: {e}. Pastikan Neo4j berjalan dan kredensial benar.")
        return None

def insert_cv_to_neo4j(cv_data, uri, username, password):
    driver = get_neo4j_driver(uri, username, password)
    if not driver:
        return False

    def _insert_cv(tx, data):
        email = data.get("email")
        name = data.get("name", "")
        if email and email.strip():
            unique_id = email.strip()
        elif name and name.strip():
            unique_id = name.strip()
        else:
            import uuid
            unique_id = str(uuid.uuid4())

        # Hapus data lama berdasarkan unique_id
        tx.run("MATCH (p:Person {email: $email}) DETACH DELETE p", email=unique_id)
        tx.run("""
            MERGE (p:Person {email: $email})
            SET p.name = $name,
                p.phone = $phone,
                p.linkedin = $linkedin,
                p.location = $location
        """, email=unique_id, name=name, phone=data.get("phone", ""),
             linkedin=data.get("linkedin", ""), location=data.get("location", ""))

        current_person_id = unique_id

        # Pastikan current_person_id ada sebelum membuat relasi
        if not current_person_id:
            print("ERROR: Tidak dapat menentukan ID unik untuk Person.")
            return

        for edu in data.get("education", []):
            if any(edu.values()):
                institution = edu.get("institution") or ""
                degree = edu.get("degree") or ""
                major = edu.get("major") or ""
                start_date = edu.get("start_date") or ""
                end_date = edu.get("end_date") or ""
                gpa = edu.get("gpa") or ""
                tx.run("""
                    MERGE (e:Education {
                        institution: $institution,
                        degree: $degree,
                        major: $major
                    })
                    SET e.start_date = $start_date,
                        e.end_date = $end_date,
                        e.gpa = $gpa
                    MERGE (p:Person {email: $email_id})
                    MERGE (p)-[:HAS_EDUCATION]->(e)
                """, institution=institution, degree=degree, major=major,
                     start_date=start_date, end_date=end_date, gpa=gpa, email_id=current_person_id)

        for exp in data.get("experience", []):
            if any(exp.values()):
                organization = exp.get("organization") or ""
                role = exp.get("role") or ""
                start_date = exp.get("start_date") or ""
                end_date = exp.get("end_date") or ""
                description = exp.get("description") or ""
                tx.run("""
                    MERGE (x:Experience {
                        organization: $organization,
                        role: $role,
                        start_date: $start_date,
                        end_date: $end_date
                    })
                    SET x.description = $description
                    MERGE (p:Person {email: $email_id})
                    MERGE (p)-[:HAS_EXPERIENCE]->(x)
                """, organization=organization, role=role,
                     start_date=start_date, end_date=end_date,
                     description=description, email_id=current_person_id)
        
        for award in data.get("awards", []):
            if any(award.values()):
                name = award.get("name") or ""
                start_date = award.get("start_date") or ""
                end_date = award.get("end_date") or ""
                description = award.get("description") or ""
                tx.run("""
                    MERGE (a:Award {name: $name})
                    SET a.start_date = $start_date, a.end_date = $end_date, a.description = $description
                    MERGE (p:Person {email: $email_id})
                    MERGE (p)-[:RECEIVED_AWARD]->(a)
                """, name=name, start_date=start_date, end_date=end_date, description=description, email_id=current_person_id)

        for cert in data.get("certifications", []):
            if any(cert.values()):
                name = cert.get("name") or ""
                start_date = cert.get("start_date") or ""
                end_date = cert.get("end_date") or ""
                tx.run("""
                    MERGE (c:Certification {name: $name})
                    SET c.start_date = $start_date, c.end_date = $end_date
                    MERGE (p:Person {email: $email_id})
                    MERGE (p)-[:HAS_CERTIFICATION]->(c)
                """, name=name, start_date=start_date, end_date=end_date, email_id=current_person_id)

        skills_data = data.get("skills", {})
        for category, skills_list in skills_data.items():
            if isinstance(skills_list, list):
                for skill in skills_list:
                    skill_name = skill.strip()
                    if skill_name:
                        tx.run("""
                            MERGE (s:Skill {name: $skill_name})
                            MERGE (p:Person {email: $email_id})
                            MERGE (p)-[:HAS_SKILL {category: $category}]->(s)
                        """, skill_name=skill_name, email_id=current_person_id, category=category)

    try:
        with driver.session() as session_neo4j:
            session_neo4j.write_transaction(_insert_cv, cv_data)
        driver.close()
        print("INFO: CV data inserted/updated into Neo4j successfully.")
        return True
    except Exception as e:
        print(f"ERROR: Gagal memasukkan data CV ke Neo4j: {e}")
        return False

def insert_jobs_to_neo4j(job_csv_path, uri, username, password):
    driver = get_neo4j_driver(uri, username, password)
    if not driver:
        return False
    
    try:
        data = pd.read_csv(job_csv_path, sep=';')
        # Pastikan kolom 'required_skills' dibaca dengan benar, bahkan jika ada string kosong atau format berbeda
        data['required_skills'] = data['required_skills'].apply(lambda x: ast.literal_eval(str(x)) if isinstance(x, str) and x.strip() else [])

        def _insert_data(tx, position, skills):
            tx.run("""
                MERGE (p:Position {name: $position})
                WITH p
                UNWIND $skills AS skill_name
                    MERGE (s:Skill {name: skill_name})
                    MERGE (p)-[:REQUIRES]->(s)
            """, position=position, skills=skills)

        with driver.session() as session_neo4j:
            # Hapus semua node Position dan relasinya sebelum insert baru untuk menghindari duplikasi
            session_neo4j.write_transaction(lambda tx: tx.run("MATCH (j:Position) DETACH DELETE j"))
            print("INFO: Existing job data in Neo4j cleared.")

            for _, row in data.iterrows():
                position = row['position_title']
                skills = row['required_skills']
                if position and skills:
                    session_neo4j.write_transaction(_insert_data, position, skills)
        driver.close()
        print("INFO: Job data inserted into Neo4j successfully.")
        return True
    except Exception as e:
        print(f"ERROR: Gagal memasukkan data pekerjaan ke Neo4j: {e}")
        return False

def delete_cv_from_neo4j(email, uri, username, password):
    driver = get_neo4j_driver(uri, username, password)
    if not driver:
        return False
    def _delete_person(tx, email_to_delete):
        tx.run("""
            MATCH (p:Person {email: $email_to_delete})
            DETACH DELETE p
        """, email_to_delete=email_to_delete)
    try:
        with driver.session() as session_neo4j:
            session_neo4j.write_transaction(_delete_person, email)
        driver.close()
        print(f"INFO: CV data for {email} deleted from Neo4j.")
        return True
    except Exception as e:
        print(f"WARNING: Gagal menghapus data CV dari Neo4j untuk email '{email}': {e}")
        return False

def visualize_cv_and_jobs(email, top_jobs, uri, username, password):
    driver = get_neo4j_driver(uri, username, password)
    if not driver:
        return "" # Mengembalikan string kosong jika driver tidak tersedia

    net = Network(height="650px", width="100%", notebook=False, directed=True, bgcolor="#f9f9f9",
                  cdn_resources='remote') # Gunakan remote CDN untuk pyvis

    options_dict = {
        "nodes": {
            "borderWidth": 2,
            "borderWidthSelected": 6,
            "shadow": {"enabled": True, "color": "rgba(0,0,0,0.10)", "size": 10, "x": 2, "y": 2},
            "font": {"size": 18, "color": "#222", "face": "Inter, Noto Sans, sans-serif", "strokeWidth": 0, "align": "center"},
            "shape": "dot",
            "scaling": {"min": 20, "max": 50},
            "physics": {"enabled": True}
        },
        "edges": {
            "shadow": {"enabled": True, "color": "rgba(0,0,0,0.08)", "size": 6, "x": 1, "y": 1},
            "smooth": {"type": "dynamic", "forceDirection": "none", "roundness": 0.5},
            "font": {"size": 14, "color": "#555", "face": "Inter, Noto Sans, sans-serif", "align": "middle"},
            "color": {"inherit": False},
            "width": 2
        },
        "physics": {
            "enabled": True,
            "barnesHut": {"gravitationalConstant": -20000, "centralGravity": 0.3, "springLength": 120, "springConstant": 0.04, "damping": 0.09, "avoidOverlap": 1}
        },
        "interaction": {
            "hover": True,
            "hoverConnectedEdges": True,
            "selectConnectedEdges": True,
            "zoomView": True,
            "navigationButtons": True
        },
        "layout": {
            "improvedLayout": True,
            "randomSeed": 42
        }
    }
    net.set_options(json.dumps(options_dict))

    with driver.session() as session_neo4j:
        person_result = session_neo4j.run("""
            MATCH (p:Person {email: $email})
            OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
            RETURN p, collect(s.name) as skills
        """, email=email)
        person_record = person_result.single()

        if not person_record:
            driver.close()
            print("WARNING: Data CV tidak ditemukan di Neo4j untuk visualisasi.")
            return "" 

        person_node = person_record["p"]
        person_skills = person_record["skills"]
        
        # Node CV (Person)
        net.add_node(person_node["email"], label=person_node.get("name", person_node["email"]), 
                     color={"background": "#6c63ff", "border": "#4A43DB", "highlight": "#9C27B0"}, 
                     shape="diamond", 
                     size=40, borderWidth=4, 
                     font={"color": "white", "size": 18, "face": "Inter, sans-serif", "strokeWidth": 1.2, "strokeColor": "rgba(0,0,0,1)"}) 
        
        cv_skill_set = set()
        for skill in person_skills:
            if skill:
                cv_skill_set.add(skill.lower())
                # Skill CV
                net.add_node(f"skill_cv_{skill.lower()}", label=skill, 
                             color={"background": "#38bdf8", "border": "#0ea5e9", "highlight": "#bae6fd"}, 
                             shape="ellipse", 
                             size=32, borderWidth=2,
                             font={"color": "#0f172a", "size": 16, "face": "Inter, sans-serif", "bold": True})
                # Edge HAS_SKILL
                net.add_edge(person_node["email"], f"skill_cv_{skill.lower()}", 
                             label="HAS_SKILL", color={"color": "#38bdf8"}, width=2)
        
        for job in top_jobs:
            job_title = job["position_title"]
            job_node_id = f"job_{job_title}"
            # Node Posisi Pekerjaan
            net.add_node(job_node_id, label=job_title, 
                         color={"background": "#7ED957", "border": "#5CB837", "highlight": "#90EE90"}, 
                         shape="box", 
                         size=40, borderWidth=4,
                         font={"color": "white", "size": 18, "face": "Inter, sans-serif", "bold": True})
            
            job_result = session_neo4j.run("""
                MATCH (p:Position {name: $job_title})-[:REQUIRES]->(s:Skill)
                RETURN collect(s.name) as req_skills
            """, job_title=job_title)
            
            job_result_record = job_result.single()
            job_skills = job_result_record["req_skills"] if job_result_record and "req_skills" in job_result_record else []

            for skill in job_skills:
                if skill:
                    skill_lower = skill.lower()
                    if skill_lower in cv_skill_set:
                        # Edge REQUIRES (skill di CV)
                        net.add_edge(job_node_id, f"skill_cv_{skill_lower}", 
                                     label="REQUIRES", color={"color": "#fbbf24"}, width=2)
                    else:
                        # Skill Pekerjaan (tidak di CV)
                        net.add_node(f"jobskill_{job_title}_{skill_lower}", label=skill, 
                                     color={"background": "#fbbf24", "border": "#f59e42", "highlight": "#fde68a"}, 
                                     shape="ellipse", size=28, borderWidth=2,
                                     font={"color": "#78350f", "size": 14, "face": "Inter, sans-serif", "bold": True})
                        # Edge REQUIRES (skill tidak di CV)
                        net.add_edge(job_node_id, f"jobskill_{job_title}_{skill_lower}", 
                                     label="REQUIRES", color={"color": "#fbbf24"}, width=2)
            
            # Edge Kedekatan (Similarity)
            net.add_edge(person_node["email"], job_node_id, 
                         color={"color": "#22c55e"}, width=6, label=f"{job['similarity_score']:.2f}",
                         font={"color": "#16a34a", "size": 18, "face": "Inter, sans-serif", "bold": True}) 
    driver.close()
    # Generate HTML string
    return net.generate_html()

# --- Auto insert jobRequirement.csv to Neo4j ONCE per app startup ---
# Ini akan dijalankan sekali saat aplikasi Flask pertama kali di-load
# Gunakan mekanisme ini agar data jobs masuk ke Neo4j
with app.app_context(): # Pastikan ini berjalan dalam konteks aplikasi Flask
    driver_check = get_neo4j_driver(NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    if driver_check:
        try:
            with driver_check.session() as session_check:
                # Cek apakah ada node Position, jika tidak ada, baru insert
                result = session_check.run("MATCH (p:Position) RETURN count(p) as count").single()
                if result and result["count"] == 0: 
                    print("INFO: Memasukkan data pekerjaan dari CSV ke Neo4j...")
                    insert_jobs_to_neo4j(job_csv_path, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
                    print("INFO: Data pekerjaan berhasil dimasukkan ke Neo4j.")
                else:
                    print("INFO: Data pekerjaan sudah ada di Neo4j. Tidak perlu insert ulang.")
        except Exception as e:
            print(f"WARNING: Gagal auto-masukkan atau cek data pekerjaan di Neo4j: {e}")
        finally:
            driver_check.close()
    else:
        print("WARNING: Neo4j driver tidak tersedia saat startup. Data pekerjaan tidak dapat di-insert secara otomatis.")


# --- Rute Aplikasi ---

# Rute untuk halaman utama (index.html)
@app.route('/')
def index():
    return render_template('index.html')

# Rute untuk halaman upload CV (upload.html)
@app.route('/upload.html')
def upload_page():
    # Pastikan session bersih saat masuk ke halaman upload baru
    session.pop('cv_data', None)
    session.pop('recommendations', None)
    session.pop('cv_skills', None)
    session.pop('uploaded_file_path', None)
    session.pop('extracted_cv_email', None)
    session.pop('temp_dir', None) # Pastikan temp_dir juga bersih
    return render_template('upload.html')

# Rute untuk menangani proses upload file (metode POST) dan memprosesnya
@app.route('/upload', methods=['POST'])
def upload_file():
    message = None
    message_type = None

    if request.method == 'POST':
        if 'cv_file' not in request.files:
            message = "Tidak ada bagian file di dalam request."
            message_type = "error"
            return render_template('upload.html', message=message, message_type=message_type)

        file = request.files['cv_file']

        if file.filename == '':
            message = "Tidak ada file terpilih."
            message_type = "error"
            return render_template('upload.html', message=message, message_type=message_type)

        if file and allowed_file(file.filename):
            try:
                temp_dir = tempfile.mkdtemp()
                # secure_filename penting untuk keamanan
                temp_file_path = os.path.join(temp_dir, secure_filename(file.filename))
                file.save(temp_file_path)

                session['uploaded_file_path'] = temp_file_path
                session['temp_dir'] = temp_dir # Simpan path temp_dir di session untuk dihapus nanti

                # Proses ekstraksi teks
                text = extract_text(temp_file_path)
                if not text:
                    message = "Gagal mengekstrak teks dari file CV. Pastikan file tidak kosong atau rusak."
                    message_type = "error"
                    return render_template('upload.html', message=message, message_type=message_type)

                # Proses NER dengan Gemini
                ner_result = extract_ner_from_cv(text, cv_extraction_prompt)
                if "error" in ner_result:
                    error_msg = f"Ekstraksi informasi CV gagal: {ner_result.get('error')}. Coba lagi atau periksa format CV Anda."
                    print(f"DEBUG: NER Error: {ner_result.get('raw_response')}")
                    message = error_msg
                    message_type = "error"
                    return render_template('upload.html', message=message, message_type=message_type)

                session['cv_data'] = ner_result # Simpan semua data CV hasil ekstraksi di session

                extracted_email = ner_result.get("email")
                session['extracted_cv_email'] = extracted_email # Simpan email untuk Neo4j

                # Simpan data CV ke Neo4j
                # Perbaikan: Hapus data lama dulu jika email terdeteksi
                if extracted_email and extracted_email.strip():
                    delete_cv_from_neo4j(extracted_email, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
                    insert_success = insert_cv_to_neo4j(ner_result, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
                    if not insert_success:
                        message = "Ekstraksi CV berhasil, tapi gagal menyimpan data ke Neo4j."
                        message_type = "warning"
                        # Tetap lanjut ke halaman skills meskipun Neo4j gagal simpan
                else:
                    print("WARNING: Email tidak terdeteksi dari CV. Data CV akan disimpan tanpa email unik di Neo4j atau mungkin duplikat.")
                    # Jika tidak ada email, coba simpan tanpa menghapus yang lama.
                    # Perhatikan bahwa ini bisa menyebabkan duplikasi di Neo4j jika CV yang sama diupload lagi tanpa email.
                    insert_success = insert_cv_to_neo4j(ner_result, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
                    if not insert_success:
                        message = "Ekstraksi CV berhasil, tapi gagal menyimpan data ke Neo4j (email tidak terdeteksi)."
                        message_type = "warning"
                
                # Ambil skills dari CV
                cv_skills = []
                skills_dict = ner_result.get("skills", {})
                for category, skills_list in skills_dict.items():
                    if isinstance(skills_list, list):
                        cv_skills.extend([s.strip().lower() for s in skills_list if s and s.strip()])
                session['cv_skills'] = cv_skills

                if not cv_skills:
                    message = "Tidak ada skill yang terdeteksi dari CV Anda. Rekomendasi mungkin tidak akurat."
                    message_type = "warning"
                else:
                    message = "CV berhasil diunggah dan skill terdeteksi!"
                    message_type = "success"

                # Redirect ke halaman skills
                return render_template('skills.html', cv_skills=cv_skills, message=message, message_type=message_type)

            except Exception as e:
                message = f"Terjadi kesalahan saat memproses file CV: {e}. Coba lagi."
                message_type = "error"
                print(f"ERROR: General upload/processing error: {e}")
                return render_template('upload.html', message=message, message_type=message_type)
        else:
            message = "Ekstensi file tidak diizinkan atau terjadi kesalahan upload."
            message_type = "error"
            return render_template('upload.html', message=message, message_type=message_type)
    
    # Jika request bukan POST, redirect ke halaman upload
    return redirect(url_for('upload_page'))

# Rute untuk menampilkan skill yang sudah diekstrak
@app.route('/skills')
def skills_page():
    cv_skills = session.get('cv_skills', [])
    message = request.args.get('message') # Ambil pesan dari redirect sebelumnya jika ada
    message_type = request.args.get('message_type')
    return render_template('skills.html', cv_skills=cv_skills, message=message, message_type=message_type)

# Rute untuk menghitung rekomendasi dan menampilkan hasilnya
@app.route('/get_recommendations')
def get_job_recommendations():
    cv_skills = session.get('cv_skills', [])
    extracted_cv_email = session.get('extracted_cv_email')
    
    recommendations = []
    if cv_skills and job_data and model is not None:
        for job_title, job_info in job_data.items():
            req_skills = job_info.get("required_skills", [])
            sim_score = calculate_semantic_similarity(cv_skills, req_skills)
            if sim_score >= 0.5: # Ambang batas yang sama seperti di Streamlit
                recommendations.append({
                    "position_title": job_title,
                    "similarity_score": sim_score
                })
        recommendations.sort(key=lambda x: x["similarity_score"], reverse=True)
        recommendations = recommendations[:5] # Ambil top 5

    session['recommendations'] = recommendations # Simpan rekomendasi ke session

    html_graph = ""
    if extracted_cv_email and recommendations:
        html_graph = visualize_cv_and_jobs(extracted_cv_email, recommendations, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    elif not extracted_cv_email:
        print("INFO: Tidak ada email CV terdeteksi, visualisasi grafik tidak dibuat.")
    elif not recommendations:
        print("INFO: Tidak ada rekomendasi pekerjaan yang cocok, visualisasi grafik tidak dibuat.")

    return render_template('result.html', 
                           cv_skills=cv_skills, # Mungkin tidak digunakan di results.html, tapi jaga-jaga
                           recommendations=recommendations, 
                           html_graph=html_graph,
                           extracted_cv_email=extracted_cv_email)

# Rute untuk mereset aplikasi (kembali ke awal)
@app.route('/reset')
def reset_app():
    uploaded_file_path = session.get("uploaded_file_path")
    temp_dir = session.get("temp_dir")
    extracted_cv_email = session.get("extracted_cv_email")

    if uploaded_file_path and os.path.exists(uploaded_file_path):
        try:
            os.remove(uploaded_file_path)
            print(f"INFO: Temporary CV file {uploaded_file_path} deleted.")
        except Exception as e:
            print(f"WARNING: Gagal menghapus file CV sementara {uploaded_file_path}: {e}")
    
    if temp_dir and os.path.exists(temp_dir):
        try:
            shutil.rmtree(temp_dir)
            print(f"INFO: Temporary directory {temp_dir} deleted.")
        except Exception as e:
            print(f"WARNING: Failed to delete temporary directory {temp_dir}: {e}")
    
    # Hapus data CV dari Neo4j jika ada email
    if extracted_cv_email and extracted_cv_email.strip():
        try:
            delete_cv_from_neo4j(extracted_cv_email, NEO4J_URI, NEO4J_USER, NEO4J_PASS)
            print(f"INFO: CV data ({extracted_cv_email}) berhasil dihapus dari Neo4j.")
        except Exception as e:
            print(f"WARNING: Gagal menghapus data CV lama dari Neo4j: {e}")

    session.clear() # Hapus semua data dari session
    print("INFO: Session cleared. Resetting application.")
    return redirect(url_for('index'))


# --- Fungsi untuk menjalankan aplikasi ---
if __name__ == '__main__':
    # Pastikan folder upload ada saat aplikasi dijalankan
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    # Jalankan aplikasi dalam mode debug (otomatis reload, info error)
    # Penting: Jangan gunakan debug=True di produksi!
    app.run(debug=True)
